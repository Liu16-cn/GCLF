import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from ..utils import MetricsTop, dict_to_str
from .HingeLoss import HingeLoss
from .misc import get_ckpt_path


logger = logging.getLogger('MMSA')


class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse


class GCLF():
    """Trainer of GCLF.

    Losses:
      - DLF losses: task / reconstruction / specific / orthogonality / hinge sim.
      - L_gate: sparsity of the complementary information gates (CIG).
      - L_cl: language-anchored dual contrastive learning
              (sample-level supervised contrastive + category-level prototype).
      - L_cf: counterfactual debiasing (prediction consistency, anchor alignment
              and gate-margin supervision on same-class modality swaps).
    """

    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss()
        self.cosine = nn.CosineEmbeddingLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()
        self.sim_loss = HingeLoss()

        # GCLF hyper-parameters
        self.use_cig = bool(getattr(args, 'use_cig', True))
        self.use_dual_contrastive = bool(getattr(args, 'use_dual_contrastive', True))
        self.use_proto = bool(getattr(args, 'use_proto', True))
        self.use_counterfactual = bool(getattr(args, 'use_counterfactual', True))
        self.use_lang_cf = bool(getattr(args, 'use_lang_cf', False))
        self.w_lang_cf = float(getattr(args, 'lang_cf_weight', 0.02))
        self.temperature = float(getattr(args, 'cl_temperature', 0.1))
        self.w_gate = float(getattr(args, 'gate_weight', 0.01))
        self.w_cl = float(getattr(args, 'cl_weight', 0.05))
        self.w_cf = float(getattr(args, 'cf_weight', 0.05))
        self.cf_margin = float(getattr(args, 'cf_margin', 0.1))
        self.n_proto = int(getattr(args, 'n_proto_classes', 3))
        self.label_thr = float(getattr(args, 'cl_label_threshold', 0.1))

        # ---- P0 additions -------------------------------------------------
        # R2-3: ReZero activation lower bound + weight of the usage loss
        self.alpha_min = float(getattr(args, 'graph_alpha_min', 0.0))
        self.w_use = float(getattr(args, 'graph_use_loss_weight', 0.1))
        # R1-6: weight of the language head inside the hierarchical task loss
        self.task_lang_w = float(getattr(args, 'task_lang_weight', 3.0))
        # R2-6/R2-8: intensity-aware soft positive weights instead of hard
        # three-class membership
        self.cl_soft = bool(getattr(args, 'cl_soft', False))
        self.cl_sigma = float(getattr(args, 'cl_sigma', 0.5))
        # R2-7: contrastive anchors accumulated across the gradient-accumulation
        # window (16 x update_epochs) instead of a single micro-batch of 16
        self.cl_queue = bool(getattr(args, 'cl_queue', False))
        # R1-1: partner selection for the swap intervention
        self.cf_pair = str(getattr(args, 'cf_pair', 'cycle'))
        self.cf_max_dy = float(getattr(args, 'cf_max_dy', 0.0))
        # R3-7: prediction-consistency and representation-consistency terms
        # weighted separately
        self.w_cf_pred = float(getattr(args, 'cf_pred_weight', 1.0))
        self.w_cf_repr = float(getattr(args, 'cf_repr_weight', 1.0))
        # R1-2: modality dropout, forces the remaining evidence to be used
        self.mod_dropout = float(getattr(args, 'modality_dropout', 0.0))
        self.lang_cf_mode = str(getattr(args, 'lang_cf_mode', 'random'))
        self._queue_a, self._queue_y = [], []

    # ------------------------------------------------------------------
    # auxiliary losses
    # ------------------------------------------------------------------
    def _class_ids(self, labels):
        """Map regression labels to discrete polarity classes (for contrastive
        learning and counterfactual pairing)."""
        labels = labels.view(-1)
        cls = torch.zeros(labels.size(0), dtype=torch.long, device=labels.device)
        cls[labels < -self.label_thr] = 0
        cls[(labels >= -self.label_thr) & (labels <= self.label_thr)] = 1
        cls[labels > self.label_thr] = 2
        return cls.clamp(max=self.n_proto - 1)

    def _build_cf_perm(self, cls_ids):
        """Build a within-batch permutation that maps each sample to a
        same-class partner (cyclic shift inside each class). Samples without a
        partner map to themselves (masked out later)."""
        batch_size = cls_ids.size(0)
        device = cls_ids.device
        cf_perm = torch.arange(batch_size, device=device)
        for c in range(self.n_proto):
            idx = (cls_ids == c).nonzero(as_tuple=False).squeeze(1)
            if idx.numel() >= 2:
                cf_perm[idx] = torch.cat([idx[-1:], idx[:-1]])
        cf_mask = cf_perm != torch.arange(batch_size, device=device)
        return cf_perm, cf_mask

    def _build_cf_perm_nn(self, feats, labels):
        """Nearest same-class partner in the shared space (R1-1).

        The swap then stays close to the data manifold, instead of pairing two
        arbitrary same-polarity samples. Samples whose nearest same-class
        neighbour differs by more than `cf_max_dy` in label are left unpaired
        (masked out of L_cf).
        """
        n = feats.size(0)
        device = feats.device
        eye = torch.eye(n, dtype=torch.bool, device=device)
        idx = torch.arange(n, device=device)
        if n < 2:
            return idx, torch.zeros(n, dtype=torch.bool, device=device)
        f = F.normalize(feats.detach().float(), dim=-1)
        sim = f @ f.t()
        cls = self._class_ids(labels)
        lab = labels.view(-1)
        ok = (cls.view(-1, 1) == cls.view(1, -1)) & (~eye)
        if self.cf_max_dy > 0:
            ok = ok & ((lab.view(-1, 1) - lab.view(1, -1)).abs() <= self.cf_max_dy)
        has = ok.any(dim=1)
        sim = sim.masked_fill(~ok, -1e4)
        best = sim.argmax(dim=1)
        return torch.where(has, best, idx), has

    def _pos_mask(self, cls_ids):
        """同一极性类别内的成对正样本掩码（去除自身）。"""
        batch_size = cls_ids.size(0)
        eye = torch.eye(batch_size, dtype=torch.bool, device=cls_ids.device)
        return (cls_ids.view(-1, 1) == cls_ids.view(1, -1)) & (~eye)

    def _supcon(self, anchor, cls_ids, temperature, pos_mask=None, labels=None,
                soft=False, sigma=0.5):
        """Sample-level supervised contrastive loss (self excluded).

        With soft=True the positive weight is a function of the label distance,
        w_ij = exp(-|y_i - y_j| / sigma), so y=0.2 and y=3.0 are no longer
        treated as equally positive (R2-6/R2-8: a hard polarity threshold cuts
        through utterances of similar intensity).
        """
        n = anchor.size(0)
        if n < 2:
            return torch.zeros((), device=anchor.device)
        eye = torch.eye(n, dtype=torch.bool, device=anchor.device)
        if pos_mask is None:
            pos_mask = (cls_ids.view(-1, 1) == cls_ids.view(1, -1)) & (~eye)
        if soft and labels is not None:
            lab = labels.view(-1).float()
            w = torch.exp(-(lab.view(-1, 1) - lab.view(1, -1)).abs() / max(sigma, 1e-6))
            w = w * pos_mask.float()
        else:
            w = pos_mask.float()
        denom = w.sum(dim=1)
        valid = denom > 0
        if not bool(valid.any()):
            return torch.zeros((), device=anchor.device)
        sim = anchor @ anchor.t() / temperature
        sim = sim.masked_fill(eye, float('-inf'))
        logits = torch.log_softmax(sim, dim=-1)
        masked_logits = torch.where(w > 0, logits, torch.zeros_like(logits))
        loss = -(w * masked_logits).sum(dim=1) / denom.clamp(min=1e-8)
        return loss[valid].mean()

    def _prototype_loss(self, model, anchor, cls_ids, temperature):
        """Category-level contrastive loss against learnable prototypes."""
        prototypes = F.normalize(model.prototypes, dim=-1)
        sim = anchor @ prototypes.t() / temperature
        log_probs = F.log_softmax(sim, dim=-1)
        return -log_probs.gather(1, cls_ids.view(-1, 1)).mean()

    # ------------------------------------------------------------------
    # training / testing
    # ------------------------------------------------------------------
    def do_train(self, model, dataloader, return_epoch_results=False):
        params = model[0].parameters()

        optimizer = optim.Adam(params, lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, verbose=True, patience=self.args.patience)

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0
        queue_len = max(0, int(self.args.update_epochs) - 1) if self.cl_queue else 0
        self._queue_a, self._queue_y = [], []

        while True:
            epochs += 1
            y_pred, y_true = [], []
            for mod in model:
                mod.train()

            train_loss = 0.0
            stat_gate = stat_cl = stat_cf = stat_lang_cf = stat_use = 0.0
            stat_cf_pred = stat_cf_repr = 0.0
            stat_alpha = None
            stat_g_a = stat_g_v = None
            left_epochs = self.args.update_epochs
            with tqdm(dataloader['train']) as td:
                for batch_data in td:
                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)

                    # modality dropout (R1-2): force the remaining evidence to
                    # carry the decision instead of the saturated text path
                    if self.mod_dropout > 0 and float(torch.rand(1)) < self.mod_dropout:
                        if int(torch.randint(0, 2, (1,))) == 0:
                            audio = torch.zeros_like(audio)
                        else:
                            vision = torch.zeros_like(vision)

                    # counterfactual pairing
                    cls_ids = self._class_ids(labels)
                    if self.cf_pair == 'nn':
                        # pairing needs features from the same forward pass, so
                        # run the clean pass first and reuse its cached features
                        output = model[0](text, audio, vision)
                        cf_perm, cf_mask = self._build_cf_perm_nn(output['c_fusion'], labels)
                        if self.use_counterfactual and cf_mask.any():
                            out_cf, lfa_cf = model[0].counterfactual_forward(output, cf_perm)
                            output['output_logit_cf'] = out_cf
                            output['lang_anchor_cf'] = lfa_cf['lang_anchor']
                            output['g_a_cf'] = lfa_cf['g_a']
                            output['g_v_cf'] = lfa_cf['g_v']
                    else:
                        cf_perm, cf_mask = self._build_cf_perm(cls_ids)
                        output = model[0](text, audio, vision, cf_perm=cf_perm)

                    # ---------- DLF losses ----------
                    loss_task_all = self.criterion(output['output_logit'], labels)
                    loss_task_l_hetero = self.criterion(output['logits_l_hetero'], labels)
                    loss_task_v_hetero = self.criterion(output['logits_v_hetero'], labels)
                    loss_task_a_hetero = self.criterion(output['logits_a_hetero'], labels)
                    loss_task_c = self.criterion(output['logits_c'], labels)
                    loss_task = 1 * (1 * loss_task_all + 1 * loss_task_c
                                     + self.task_lang_w * loss_task_l_hetero
                                     + 1 * loss_task_v_hetero + 1 * loss_task_a_hetero)

                    loss_recon_l = self.MSE(output['recon_l'], output['origin_l'])
                    loss_recon_v = self.MSE(output['recon_v'], output['origin_v'])
                    loss_recon_a = self.MSE(output['recon_a'], output['origin_a'])
                    loss_recon = loss_recon_l + loss_recon_v + loss_recon_a

                    loss_sl_slr = self.MSE(output['s_l'].permute(1, 2, 0), output['s_l_r'])
                    loss_sv_slv = self.MSE(output['s_v'].permute(1, 2, 0), output['s_v_r'])
                    loss_sa_sla = self.MSE(output['s_a'].permute(1, 2, 0), output['s_a_r'])
                    loss_s_sr = loss_sl_slr + loss_sv_slv + loss_sa_sla

                    if self.args.dataset_name == 'mosi':
                        num = 50
                    elif self.args.dataset_name == 'mosei':
                        num = 10
                    elif self.args.dataset_name == 'sims':
                        num = 50

                    cosine_similarity_s_c_l = self.cosine(
                        output['s_l'].reshape(-1, num), output['c_l'].reshape(-1, num),
                        torch.tensor([-1]).to(self.args.device))
                    cosine_similarity_s_c_v = self.cosine(
                        output['s_v'].reshape(-1, num), output['c_v'].reshape(-1, num),
                        torch.tensor([-1]).to(self.args.device))
                    cosine_similarity_s_c_a = self.cosine(
                        output['s_a'].reshape(-1, num), output['c_a'].reshape(-1, num),
                        torch.tensor([-1]).to(self.args.device))
                    loss_ort = cosine_similarity_s_c_l + cosine_similarity_s_c_v + cosine_similarity_s_c_a

                    c_l, c_v, c_a = output['c_l_sim'], output['c_v_sim'], output['c_a_sim']
                    ids, feats = [], []
                    for i in range(labels.size(0)):
                        feats.append(c_l[i].view(1, -1))
                        feats.append(c_v[i].view(1, -1))
                        feats.append(c_a[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                    feats = torch.cat(feats, dim=0)
                    ids = torch.cat(ids, dim=0)
                    loss_sim = self.sim_loss(ids, feats)

                    # ---------- GCLF losses ----------
                    loss_gate = torch.zeros((), device=self.args.device)
                    loss_cl = torch.zeros((), device=self.args.device)
                    loss_cf = torch.zeros((), device=self.args.device)
                    loss_lang_cf = torch.zeros((), device=self.args.device)
                    loss_use = torch.zeros((), device=self.args.device)

                    # L_gate: sparsity of complementary information gates
                    if self.use_cig and output['g_a'] is not None:
                        loss_gate = (output['g_a'].mean() + output['g_v'].mean()
                                     + output['g_a_t'].mean() + output['g_v_t'].mean()) / 4.0

                    # L_cl: language-anchored contrastive learning, optionally
                    # over the accumulated queue and with soft positive weights
                    if self.use_dual_contrastive:
                        anchor = output['lang_anchor']
                        if queue_len > 0 and self._queue_a:
                            anc = torch.cat(self._queue_a + [anchor], dim=0)
                            lab = torch.cat(self._queue_y + [labels.view(-1)], dim=0)
                        else:
                            anc, lab = anchor, labels.view(-1)
                        cls_all = self._class_ids(lab)
                        pos_mask = self._pos_mask(cls_all)
                        loss_cl = self._supcon(anc, cls_all, self.temperature,
                                               pos_mask=pos_mask, labels=lab,
                                               soft=self.cl_soft, sigma=self.cl_sigma)
                        if self.use_proto:
                            loss_proto = self._prototype_loss(model[0], anchor, cls_ids, self.temperature)
                            loss_cl = loss_cl + loss_proto
                        if queue_len > 0:
                            self._queue_a.append(anchor.detach())
                            self._queue_y.append(labels.view(-1).detach())
                            if len(self._queue_a) > queue_len:
                                self._queue_a.pop(0)
                                self._queue_y.pop(0)

                    # L_cf: intervention consistency, prediction / representation
                    # terms weighted separately (R3-7)
                    if self.use_counterfactual and cf_mask.any() and output.get('output_logit_cf') is not None:
                        mask = cf_mask
                        loss_cf_consist = F.mse_loss(output['output_logit_cf'][mask], output['output_logit'][mask])
                        loss_cf_align = (1.0 - F.cosine_similarity(
                            output['lang_anchor_cf'][mask], output['lang_anchor'][mask], dim=-1)).mean()
                        loss_cf = self.w_cf_pred * loss_cf_consist + self.w_cf_repr * loss_cf_align
                        stat_cf_pred += self.w_cf * self.w_cf_pred * loss_cf_consist.item()
                        stat_cf_repr += self.w_cf * self.w_cf_repr * loss_cf_align.item()
                        if self.use_cig and output.get('g_a_cf') is not None:
                            loss_cf_gate = (F.relu(output['g_a'][mask] - output['g_a_cf'][mask] + self.cf_margin).mean()
                                            + F.relu(output['g_v'][mask] - output['g_v_cf'][mask] + self.cf_margin).mean()) / 2.0
                            loss_cf = loss_cf + loss_cf_gate

                    # L_lang_cf: language-side counterfactual consistency (方案C)
                    if self.use_lang_cf and output.get('output_logit_lang_cf') is not None:
                        loss_lang_cf = F.mse_loss(output['output_logit_lang_cf'], output['output_logit'])

                    # L_use: keep the router active (R2-3). A zero-initialised
                    # ReZero scale has no gradient pressure to leave zero, so the
                    # module can stay inert; the hinge makes it pay to be used.
                    if self.alpha_min > 0 and getattr(model[0], 'graph_router', None) is not None:
                        alphas = [p.reshape(-1) for n, p in model[0].graph_router.named_parameters()
                                  if 'alpha' in n]
                        if alphas:
                            loss_use = F.relu(self.alpha_min - torch.cat(alphas)).pow(2).mean()

                    # ---------- overall loss ----------
                    combined_loss = loss_task + (loss_s_sr + loss_recon + (loss_sim + loss_ort) * 0.1) * 0.1 \
                                    + self.w_gate * loss_gate + self.w_cl * loss_cl + self.w_cf * loss_cf \
                                    + self.w_lang_cf * loss_lang_cf + self.w_use * loss_use

                    combined_loss.backward()

                    if self.args.grad_clip != -1.0:
                        params = list(model[0].parameters())
                        nn.utils.clip_grad_value_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()
                    stat_gate += self.w_gate * loss_gate.item()
                    stat_cl += self.w_cl * loss_cl.item()
                    stat_cf += self.w_cf * loss_cf.item()
                    stat_lang_cf += self.w_lang_cf * loss_lang_cf.item()
                    stat_use += self.w_use * loss_use.item()
                    if self.alpha_min > 0 and getattr(model[0], 'graph_router', None) is not None:
                        a_now = [float(p.detach().mean()) for n, p in
                                 model[0].graph_router.named_parameters() if 'alpha' in n]
                        if a_now:
                            stat_alpha = sum(a_now) if stat_alpha is None else stat_alpha + sum(a_now)
                    if output['g_a'] is not None:
                        g_a_mean = output['g_a'].mean().item()
                        g_v_mean = output['g_v'].mean().item()
                        stat_g_a = g_a_mean if stat_g_a is None else stat_g_a + g_a_mean
                        stat_g_v = g_v_mean if stat_g_v is None else stat_g_v + g_v_mean
                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())
                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    optimizer.step()

            train_loss = train_loss / len(dataloader['train'])
            n_batch = len(dataloader['train'])
            loss_detail = (f">> GCLF-loss  gate:{stat_gate / n_batch:.5f}  cl:{stat_cl / n_batch:.5f}  "
                           f"cf:{stat_cf / n_batch:.5f}  lang_cf:{stat_lang_cf / n_batch:.5f}"
                           f"  use:{stat_use / n_batch:.5f}")
            if self.use_counterfactual:
                loss_detail += (f"  cf_pred:{stat_cf_pred / n_batch:.5f}"
                                f"  cf_repr:{stat_cf_repr / n_batch:.5f}")
            if stat_g_a is not None:
                loss_detail += f"  g_a:{stat_g_a / n_batch:.3f}  g_v:{stat_g_v / n_batch:.3f}"
            if getattr(model[0], 'graph_router', None) is not None:
                al = model[0].graph_router.get_alphas()
                loss_detail += "  alpha:[" + ",".join(f"{al[k]:+.4f}" for k in sorted(al)) + "]"
            if self.cl_queue:
                loss_detail += f"  cl_queue:{len(self._queue_a) + 1}"
            logger.info(loss_detail)
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN -({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"{dict_to_str(train_results)}"
            )

            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step(val_results['Loss'])

            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                model_save_path = get_ckpt_path(self.args, self.args.cur_seed_val)
                torch.save(model[0].state_dict(), model_save_path)

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model, dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)

            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)
                    output = model(text, audio, vision)
                    loss = self.criterion(output['output_logit'], labels)
                    eval_loss += loss.item()
                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")
        return eval_results

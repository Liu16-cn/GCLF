"""
GCLF: Graph-augmented Counterfactual Language-Focused fusion network for MSA.

Built on top of DLF (AAAI 2025) with three innovations:
  1) Disentangled Modality Graph Routing (DMGR) inside the Language-Focused
     Attractor: typed relational message passing over the disentangled token
     graph (language / audio / video specific tokens + modality-shared nodes)
     routes complementary information into the language representation
     (replaces the scalar Complementary Information Gating (CIG), which was
     found unstable across seeds and kept only as an ablation variant);
  2) Language-anchored label-aware dual contrastive learning
     (sample-level supervised contrastive + category-level prototype contrastive);
  3) Causal intervention via counterfactual debiasing (in-batch swap of the
     modality-specific features of same-class samples).

When use_cig / use_graph / use_dual_contrastive / use_counterfactual are all
False, the forward pass is exactly the original DLF backbone (used for ablation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder


class _GraphBlock(nn.Module):
    """One DMGR message-passing layer.

    Node sets: language tokens (x_l), audio-attended tokens (x_a),
    video-attended tokens (x_v) and the modality-shared nodes (s).
    Typed edges, each individually switchable for the ablation table:
      - intra-modal temporal edges: offsets [-w .. +w] plus optional dilated
        offsets (e.g. +-2, +-4), so K layers see beyond the immediate
        neighbours (answers "temporal edges cover too little context");
      - cross-modal semantic edges L <-- A and L <-- V: top-k sparse attention,
        or dense attention when semantic_mode='dense';
      - shared-specific edges: every token attends to the shared nodes
        (3 last-step summaries, or K attention-pooled prototypes).
    A/V tokens are updated first (temporal + shared), then language tokens
    aggregate from the updated A/V tokens, the temporal window and the shared
    nodes -- a language-focused multi-hop propagation.
    Residuals are ReZero-style: each update is scaled by a learnable scalar
    whose initial value is configurable (`graph_alpha_init`). 0 reproduces the
    original design (module starts as the identity mapping); >0 lets the router
    contribute from the first step (answers "delayed routing pathway").
    """

    def __init__(self, d_model, top_k, dropout, alpha_init=0.0,
                 use_temporal=True, use_semantic=True, use_shared=True,
                 window=1, dilations=(), semantic_mode='topk'):
        super().__init__()
        self.scale = d_model ** -0.5
        self.top_k = int(top_k)
        self.drop = nn.Dropout(dropout)
        self.use_temporal = bool(use_temporal)
        self.use_semantic = bool(use_semantic)
        self.use_shared = bool(use_shared)
        self.semantic_mode = str(semantic_mode)
        self.offsets = self._build_offsets(window, dilations)

        # ReZero residual scales (init value configurable; 0 -> identity start)
        self.alpha_av = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.alpha_l = nn.Parameter(torch.full((1,), float(alpha_init)))

        if self.use_semantic:
            # cross-modal semantic edges (L <-- A and L <-- V)
            self.q_a = nn.Linear(d_model, d_model)
            self.k_a = nn.Linear(d_model, d_model)
            self.v_a = nn.Linear(d_model, d_model)
            self.q_v = nn.Linear(d_model, d_model)
            self.k_v = nn.Linear(d_model, d_model)
            self.v_v = nn.Linear(d_model, d_model)

        if self.use_shared:
            # shared-specific edges (each node set <-- shared nodes)
            self.q_s = nn.Linear(d_model, d_model)
            self.k_s = nn.Linear(d_model, d_model)
            self.v_s = nn.Linear(d_model, d_model)

        if self.use_temporal:
            # intra-modal temporal edges (multi-offset aggregation)
            self.w_t = nn.Linear(len(self.offsets) * d_model, d_model)

        # aggregation & residual updates
        self.n_av = int(self.use_temporal) + int(self.use_shared)
        self.n_l = 2 * int(self.use_semantic) + int(self.use_temporal) + int(self.use_shared)
        self.fuse_l = nn.Linear(max(self.n_l, 1) * d_model, d_model)
        self.fuse_av = nn.Linear(max(self.n_av, 1) * d_model, d_model)
        self.norm_l = nn.LayerNorm(d_model)
        self.norm_a = nn.LayerNorm(d_model)
        self.norm_v = nn.LayerNorm(d_model)

        self._reset_parameters()
        if not self.use_temporal and not self.use_shared:
            self.n_av = 0
        if self.n_l == 0:
            raise ValueError('_GraphBlock needs at least one edge type')

    @staticmethod
    def _build_offsets(window, dilations):
        offs = list(range(-max(1, int(window)), max(1, int(window)) + 1))
        for d in dilations or ():
            d = int(d)
            if d > 0:
                offs += [-d, d]
        out, seen = [], set()
        for o in sorted(set(offs), key=lambda x: (abs(x), x)):
            if o not in seen:
                seen.add(o)
                out.append(o)
        return out

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.)

    def _semantic(self, q, k, v):
        """Top-k sparse (or dense) graph attention: (B,Tq,d)x(B,Tk,d)->(B,Tq,d)."""
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        if self.semantic_mode == 'topk':
            k_n = max(1, min(self.top_k, scores.size(-1)))
            if k_n < scores.size(-1):
                _, top_idx = torch.topk(scores, k_n, dim=-1)
                mask = torch.zeros_like(scores).scatter(-1, top_idx, 1.0).bool()
                scores = scores.masked_fill(~mask, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        return torch.bmm(attn, v)

    def _shift(self, x, off):
        """Zero-padded shift along the time axis of (B, T, d)."""
        if off == 0:
            return x
        T = x.size(1)
        out = torch.zeros_like(x)
        if abs(off) >= T:
            return out
        if off > 0:
            out[:, :T - off, :] = x[:, off:, :]
        else:
            out[:, -off:, :] = x[:, :T + off, :]
        return out

    def _temporal(self, x):
        """Multi-offset aggregation over the sequence dimension."""
        return self.w_t(torch.cat([self._shift(x, o) for o in self.offsets], dim=-1))

    def _shared(self, x, s):
        """Attention between tokens and the modality-shared nodes."""
        q = self.q_s(x)
        k = self.k_s(s)
        v = self.v_s(s)
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        return torch.bmm(attn, v)

    def forward(self, x_l, x_a, x_v, s):
        # update A/V tokens: temporal + shared edges
        if self.n_av:
            msg_a, msg_v = [], []
            if self.use_temporal:
                msg_a.append(self._temporal(x_a))
                msg_v.append(self._temporal(x_v))
            if self.use_shared:
                msg_a.append(self._shared(x_a, s))
                msg_v.append(self._shared(x_v, s))
            x_a = x_a + self.alpha_av * self.norm_a(self.drop(self.fuse_av(torch.cat(msg_a, dim=-1))))
            x_v = x_v + self.alpha_av * self.norm_v(self.drop(self.fuse_av(torch.cat(msg_v, dim=-1))))

        # update L tokens: cross-modal (from updated A/V) + temporal + shared
        parts = []
        if self.use_semantic:
            parts.append(self._semantic(self.q_a(x_l), self.k_a(x_a), self.v_a(x_a)))
            parts.append(self._semantic(self.q_v(x_l), self.k_v(x_v), self.v_v(x_v)))
        if self.use_temporal:
            parts.append(self._temporal(x_l))
        if self.use_shared:
            parts.append(self._shared(x_l, s))
        x_l = x_l + self.alpha_l * self.norm_l(self.drop(self.fuse_l(torch.cat(parts, dim=-1))))
        return x_l, x_a, x_v


class ModalityGraphRouter(nn.Module):
    """DMGR: Disentangled Modality Graph Routing.

    Multi-layer relational message passing over the disentangled token graph.
    All token node sets share the language-attended length (T_l, B, d); the
    modality-shared nodes are either the DLF last-step summaries (3 anchors,
    `shared_mode='summary'`) or K attention-pooled prototypes read from the
    full shared sequences (`shared_mode='proto'`, keeps token-level evidence).
    The output is the residual x_l - x_l^(0), added to the language sequence in
    the LFA, replacing the scalar CIG.
    """

    def __init__(self, d_model, top_k=5, layers=2, dropout=0.1, alpha_init=0.0,
                 shared_mode='summary', n_protos=8, use_temporal=True,
                 use_semantic=True, use_shared=True, window=1, dilations=(),
                 semantic_mode='topk'):
        super().__init__()
        self.d_model = d_model
        self.shared_mode = str(shared_mode)
        self.blocks = nn.ModuleList(
            [_GraphBlock(d_model, top_k, dropout, alpha_init=alpha_init,
                         use_temporal=use_temporal, use_semantic=use_semantic,
                         use_shared=use_shared, window=window,
                         dilations=dilations, semantic_mode=semantic_mode)
             for _ in range(layers)])
        if self.shared_mode == 'proto':
            self.proto_q = nn.Parameter(torch.randn(int(n_protos), d_model) * (d_model ** -0.5))
            self.pool_k = nn.Linear(d_model, d_model)
            self.pool_v = nn.Linear(d_model, d_model)

    def _shared_nodes(self, c_l, c_v, c_a):
        """c_*: (T, B, d) shared sequences -> (B, N, d) shared nodes."""
        if self.shared_mode == 'summary':
            return torch.stack([c_l[-1], c_v[-1], c_a[-1]], dim=1)
        seq = torch.cat([c_l, c_v, c_a], dim=0)          # (3T, B, d)
        k = self.pool_k(seq).transpose(0, 1)             # (B, 3T, d)
        v = self.pool_v(seq).transpose(0, 1)
        q = self.proto_q.unsqueeze(0).expand(k.size(0), -1, -1)   # (B, K, d)
        scores = torch.bmm(q, k.transpose(1, 2)) * (self.d_model ** -0.5)
        attn = torch.softmax(scores, dim=-1)
        return torch.bmm(attn, v)                        # (B, K, d)

    def forward(self, h_l, h_a, h_v, c_l, c_v, c_a):
        # h_*: (T, B, d) -> (B, T, d); c_*: (T, B, d)
        x0 = h_l.transpose(0, 1)
        x_l = x0
        x_a = h_a.transpose(0, 1)
        x_v = h_v.transpose(0, 1)
        s = self._shared_nodes(c_l, c_v, c_a)
        for block in self.blocks:
            x_l, x_a, x_v = block(x_l, x_a, x_v, s)
        return (x_l - x0).transpose(0, 1)  # (T, B, d)

    @torch.no_grad()
    def get_alphas(self):
        """ReZero scales, for the activation diagnostic (R2-3)."""
        out = {}
        for i, b in enumerate(self.blocks):
            out['b%d.alpha_av' % i] = float(b.alpha_av.detach().cpu())
            out['b%d.alpha_l' % i] = float(b.alpha_l.detach().cpu())
        return out


class GCLF(nn.Module):
    def __init__(self, args):
        super(GCLF, self).__init__()
        if args.use_bert:
            self.text_model = BertTextEncoder(use_finetune=args.use_finetune, transformers=args.transformers,
                                              pretrained=args.pretrained)
        self.use_bert = args.use_bert
        dst_feature_dims, nheads = args.dst_feature_dim_nheads
        if args.dataset_name == 'mosi':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 375
        if args.dataset_name == 'mosei':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 500
        if args.dataset_name == 'sims':
            # CH-SIMS only ships unaligned_39.pkl: text 39 / audio 400 / vision 55
            self.len_l, self.len_a, self.len_v = 39, 400, 55
        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = dst_feature_dims
        self.num_heads = nheads
        self.layers = args.nlevels
        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask
        combined_dim_low = self.d_a
        combined_dim_high = self.d_a
        combined_dim = (self.d_l + self.d_a + self.d_v) + self.d_l * 3

        output_dim = 1

        # 1. Temporal convolutional layers for initial feature
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

        # 2. Modality-specific encoder
        self.encoder_s_l = self.get_network(self_type='l', layers=self.layers)
        self.encoder_s_v = self.get_network(self_type='v', layers=self.layers)
        self.encoder_s_a = self.get_network(self_type='a', layers=self.layers)

        #   Modality-shared encoder
        self.encoder_c = self.get_network(self_type='l', layers=self.layers)

        # 3. Decoder for reconstruct three modalities
        self.decoder_l = nn.Conv1d(self.d_l * 2, self.d_l, kernel_size=1, padding=0, bias=False)
        self.decoder_v = nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False)
        self.decoder_a = nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False)

        # for calculate cosine sim between s_x
        self.proj_cosine_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.proj_cosine_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj_cosine_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        # for align c_l, c_v, c_a
        self.align_c_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.align_c_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        self.self_attentions_c_l = self.get_network(self_type='l')
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)

        # 4 Multimodal Crossmodal Attentions
        self.trans_l_with_a = self.get_network(self_type='la', layers=self.layers)
        self.trans_l_with_v = self.get_network(self_type='lv', layers=self.layers)
        self.trans_a_with_l = self.get_network(self_type='al')
        self.trans_a_with_v = self.get_network(self_type='av')
        self.trans_v_with_l = self.get_network(self_type='vl')
        self.trans_v_with_a = self.get_network(self_type='va')
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=self.layers)
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)

        # 5. fc layers for shared features
        self.proj1_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.proj2_l_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1))
        self.out_layer_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), output_dim)
        self.proj1_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj2_v_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1))
        self.out_layer_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), output_dim)
        self.proj1_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)
        self.proj2_a_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1))
        self.out_layer_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), output_dim)

        # 6. fc layers for specific features
        self.proj1_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_l_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_v_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_a_high = nn.Linear(combined_dim_high, output_dim)

        # 7. project for fusion
        self.projector_l = nn.Linear(self.d_l, self.d_l)
        self.projector_v = nn.Linear(self.d_v, self.d_v)
        self.projector_a = nn.Linear(self.d_a, self.d_a)
        self.projector_c = nn.Linear(3 * self.d_l, 3 * self.d_l)

        # 8. final project
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

        # ================= GCLF additions =================
        self.use_cig = bool(getattr(args, 'use_cig', True))
        self.use_dual_contrastive = bool(getattr(args, 'use_dual_contrastive', True))
        self.use_counterfactual = bool(getattr(args, 'use_counterfactual', True))

        # language-side counterfactual (方案C): erase language-specific tokens
        # and re-run the LFA to counter the language-dominant bias on MOSEI.
        self.use_lang_cf = bool(getattr(args, 'use_lang_cf', False))
        self.lang_cf_mask_prob = float(getattr(args, 'lang_cf_mask_prob', 0.3))
        self.lang_cf_mode = str(getattr(args, 'lang_cf_mode', 'random'))

        # "text-only" control: keep every parameter, zero the non-verbal inputs.
        # Used to show that the non-verbal pipeline contributes nothing.
        self.nonverbal_mode = str(getattr(args, 'nonverbal_mode', 'keep'))

        # CIG: modality-level gates (sample scalar) and token-level gates
        # (per-position scalar) for the A->L and V->L branches of the LFA.
        self.gate_modality_a = self._gate_mlp(self.d_l * 2)
        self.gate_modality_v = self._gate_mlp(self.d_l * 2)
        self.gate_token_a = self._gate_mlp(self.d_l * 2)
        self.gate_token_v = self._gate_mlp(self.d_l * 2)

        # DMGR: disentangled modality graph routing (default module, replaces CIG)
        self.use_graph = bool(getattr(args, 'use_graph', True))
        self.graph_top_k = int(getattr(args, 'graph_top_k', 5))
        self.graph_layers = int(getattr(args, 'graph_layers', 2))
        self.graph_dropout = float(getattr(args, 'graph_dropout', 0.1))
        self.graph_alpha_init = float(getattr(args, 'graph_alpha_init', 0.0))
        self.graph_window = int(getattr(args, 'graph_window', 1))
        self.graph_dilations = list(getattr(args, 'graph_dilations', []) or [])
        self.graph_edge_temporal = bool(getattr(args, 'graph_edge_temporal', True))
        self.graph_edge_semantic = bool(getattr(args, 'graph_edge_semantic', True))
        self.graph_edge_shared = bool(getattr(args, 'graph_edge_shared', True))
        self.graph_semantic_mode = str(getattr(args, 'graph_semantic_mode', 'topk'))
        self.graph_shared_mode = str(getattr(args, 'graph_shared_mode', 'summary'))
        self.graph_shared_protos = int(getattr(args, 'graph_shared_protos', 8))
        if self.use_graph:
            self.graph_router = ModalityGraphRouter(
                self.d_l, top_k=self.graph_top_k,
                layers=self.graph_layers, dropout=self.graph_dropout,
                alpha_init=self.graph_alpha_init,
                shared_mode=self.graph_shared_mode,
                n_protos=self.graph_shared_protos,
                use_temporal=self.graph_edge_temporal,
                use_semantic=self.graph_edge_semantic,
                use_shared=self.graph_edge_shared,
                window=self.graph_window,
                dilations=self.graph_dilations,
                semantic_mode=self.graph_semantic_mode)

        # Capacity-matched control (no GCLF modules): extra transformer layers
        # on the language sequence, so "it is only more parameters" can be
        # tested against an equal-parameter DLF.
        self.capacity_extra_layers = int(getattr(args, 'capacity_extra_layers', 0))
        if self.capacity_extra_layers > 0:
            self.capacity_block = self.get_network(self_type='l', layers=self.capacity_extra_layers)

        # Language-anchored contrastive projector
        self.cl_projector = nn.Sequential(
            nn.Linear(self.d_l, self.d_l),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_l, self.d_l),
        )
        for layer in self.cl_projector:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.)

        # Category prototypes for prototype-level contrastive learning
        self.n_proto = int(getattr(args, 'n_proto_classes', 3))
        self.prototypes = nn.Parameter(torch.randn(self.n_proto, self.d_l))
        with torch.no_grad():
            self.prototypes.data = F.normalize(self.prototypes.data, dim=-1)

    def _gate_mlp(self, in_dim):
        m = nn.Sequential(
            nn.Linear(in_dim, self.d_l),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_l, 1),
        )
        for layer in m:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.)
        return m

    def _mask_lang_features(self, s_l, mode=None):
        """Stochastically erase language-specific tokens for the language-side
        counterfactual branch. s_l has shape (T, B, d).

        mode='random' : independent per-token erasure (original behaviour);
        mode='span'   : erasure of contiguous spans, closer to real ASR /
                        truncation failures than isolated holes;
        mode='salient': keep the most salient (largest-norm) tokens and erase
                        the rest, i.e. avoid erasing the sentiment-bearing words
                        a reviewer could argue carry the label.
        """
        mode = self.lang_cf_mode if mode is None else mode
        p = self.lang_cf_mask_prob
        if not (self.training and p > 0):
            return s_l
        T, B, _ = s_l.shape
        if mode == 'span':
            keep = (torch.rand(T, B, 1, device=s_l.device) > p).float()
            keep = F.max_pool1d(keep.permute(1, 2, 0), kernel_size=3,
                                stride=1, padding=1).permute(2, 0, 1)
            return s_l * keep
        if mode == 'salient':
            sal = s_l.detach().norm(dim=-1)                        # (T, B)
            k = max(1, int(round(T * (1.0 - p))))
            idx = sal.topk(k, dim=0).indices                       # (k, B)
            keep = torch.zeros(T, B, 1, device=s_l.device)
            keep.scatter_(0, idx.unsqueeze(-1).expand(-1, -1, 1), 1.0)
            return s_l * keep
        mask = (torch.rand(T, B, 1, device=s_l.device) > p).float()
        return s_l * mask

    def get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'al', 'vl']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'la', 'va']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'lv', 'av']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type == 'l_mem':
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = self.d_a, self.attn_dropout
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = self.d_v, self.attn_dropout
        else:
            raise ValueError("Unknown network type")

        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=max(self.layers, layers),
                                  attn_dropout=attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)

    def _lfa_branch(self, s_l, s_v, s_a, c_pool=None):
        """Language-Focused Attractor + complementary routing (CIG or DMGR).

        Args:
            s_l, s_v, s_a: modality-specific features of shape (T, B, d).
            c_pool: tuple of three modality-shared summaries (B, d), required
                when DMGR (use_graph=True) is active.
        Returns:
            dict with the enhanced language representation, per-modality heads
            and the gate values.
        """
        # L --> L
        h_ls = self.trans_l_mem(s_l)
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = h_ls[-1]

        # A --> L
        h_l_with_as = self.trans_l_with_a(s_l, s_a, s_a)
        h_as = self.trans_a_mem(h_l_with_as)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = h_as[-1]

        # V --> L
        h_l_with_vs = self.trans_l_with_v(s_l, s_v, s_v)
        h_vs = self.trans_v_mem(h_l_with_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = h_vs[-1]

        batch_size = last_h_l.size(0)
        if self.use_cig:
            # modality-level gates (conditioned on the language query)
            g_a = torch.sigmoid(self.gate_modality_a(torch.cat([last_h_l, last_h_a], dim=-1)))
            g_v = torch.sigmoid(self.gate_modality_v(torch.cat([last_h_l, last_h_v], dim=-1)))
            # token-level gates
            g_a_t = torch.sigmoid(self.gate_token_a(torch.cat([h_ls, h_as], dim=-1)))
            g_v_t = torch.sigmoid(self.gate_token_v(torch.cat([h_ls, h_vs], dim=-1)))
            # gated cross-modal complementary information
            h_as = h_as * (g_a.view(1, batch_size, 1) * g_a_t)
            h_vs = h_vs * (g_v.view(1, batch_size, 1) * g_v_t)
            lang_enh = h_ls + h_as + h_vs
            last_h_a = h_as[-1]
            last_h_v = h_vs[-1]
        elif self.use_graph:
            g_a = g_v = g_a_t = g_v_t = None
            assert c_pool is not None, "c_pool is required when use_graph=True"
            graph_enh = self.graph_router(h_ls, h_as, h_vs, *c_pool)
            lang_enh = h_ls + graph_enh
        else:
            g_a = g_v = g_a_t = g_v_t = None
            lang_enh = h_ls

        # capacity-matched control: extra plain self-attention layers instead
        # of any GCLF module (used only by the DLF+ baseline).
        if self.capacity_extra_layers > 0:
            lang_enh = self.capacity_block(lang_enh)

        last_h_enh = lang_enh[-1]  # (B, d) gated language-enhanced representation
        lang_anchor = F.normalize(self.cl_projector(lang_enh.mean(dim=0)), dim=-1)  # (B, d)

        hs_proj_l_high = self.proj2_l_high(
            F.dropout(F.relu(self.proj1_l_high(last_h_enh), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_high += last_h_enh
        logits_l_high = self.out_layer_l_high(hs_proj_l_high)

        hs_proj_v_high = self.proj2_v_high(
            F.dropout(F.relu(self.proj1_v_high(last_h_v), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_high += last_h_v
        logits_v_high = self.out_layer_v_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_a_high(
            F.dropout(F.relu(self.proj1_a_high(last_h_a), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_high += last_h_a
        logits_a_high = self.out_layer_a_high(hs_proj_a_high)

        return {
            'last_h_enh': last_h_enh,
            'hs_proj_l_high': hs_proj_l_high,
            'hs_proj_v_high': hs_proj_v_high,
            'hs_proj_a_high': hs_proj_a_high,
            'logits_l_high': logits_l_high,
            'logits_v_high': logits_v_high,
            'logits_a_high': logits_a_high,
            'lang_anchor': lang_anchor,
            'g_a': g_a,
            'g_v': g_v,
            'g_a_t': g_a_t,
            'g_v_t': g_v_t,
        }

    def _fuse_predict(self, lfa, c_fusion):
        last_h_l = torch.sigmoid(self.projector_l(lfa['hs_proj_l_high']))
        last_h_v = torch.sigmoid(self.projector_v(lfa['hs_proj_v_high']))
        last_h_a = torch.sigmoid(self.projector_a(lfa['hs_proj_a_high']))
        c_fusion = torch.sigmoid(self.projector_c(c_fusion))

        last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)

        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs
        output = self.out_layer(last_hs_proj)
        return output

    def counterfactual_forward(self, res, cf_perm):
        """Re-run the LFA + fusion head with swapped A/V modality-specific
        features. Exposed as a method so the trainer can build the pairing from
        features of the same forward pass (nearest same-class partner; see
        `cf_pair='nn'`) instead of a fixed cyclic shift.
        """
        cf_perm = cf_perm.to(res['s_l'].device).long()
        s_v_cf = res['s_v'][:, cf_perm, :]
        s_a_cf = res['s_a'][:, cf_perm, :]
        lfa_cf = self._lfa_branch(res['s_l'], s_v_cf, s_a_cf, c_pool=res['c_pool'])
        return self._fuse_predict(lfa_cf, res['c_fusion']), lfa_cf

    def forward(self, text, audio, video, cf_perm=None):
        # extraction
        if self.use_bert:
            text = self.text_model(text)
        if self.nonverbal_mode == 'zero':
            # text-only control (see __init__): same parameters, no non-verbal input
            audio = torch.zeros_like(audio)
            video = torch.zeros_like(video)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        proj_x_l = proj_x_l.permute(2, 0, 1)
        proj_x_v = proj_x_v.permute(2, 0, 1)
        proj_x_a = proj_x_a.permute(2, 0, 1)

        # disentanglement
        s_l = self.encoder_s_l(proj_x_l)
        s_v = self.encoder_s_v(proj_x_v)
        s_a = self.encoder_s_a(proj_x_a)

        c_l = self.encoder_c(proj_x_l)
        c_v = self.encoder_c(proj_x_v)
        c_a = self.encoder_c(proj_x_a)

        s_l = s_l.permute(1, 2, 0)
        s_v = s_v.permute(1, 2, 0)
        s_a = s_a.permute(1, 2, 0)

        c_l = c_l.permute(1, 2, 0)
        c_v = c_v.permute(1, 2, 0)
        c_a = c_a.permute(1, 2, 0)
        c_list = [c_l, c_v, c_a]

        c_l_sim = self.align_c_l(c_l.contiguous().view(x_l.size(0), -1))
        c_v_sim = self.align_c_v(c_v.contiguous().view(x_l.size(0), -1))
        c_a_sim = self.align_c_a(c_a.contiguous().view(x_l.size(0), -1))

        recon_l = self.decoder_l(torch.cat([s_l, c_list[0]], dim=1))
        recon_v = self.decoder_v(torch.cat([s_v, c_list[1]], dim=1))
        recon_a = self.decoder_a(torch.cat([s_a, c_list[2]], dim=1))

        recon_l = recon_l.permute(2, 0, 1)
        recon_v = recon_v.permute(2, 0, 1)
        recon_a = recon_a.permute(2, 0, 1)

        s_l_r = self.encoder_s_l(recon_l).permute(1, 2, 0)
        s_v_r = self.encoder_s_v(recon_v).permute(1, 2, 0)
        s_a_r = self.encoder_s_a(recon_a).permute(1, 2, 0)

        s_l = s_l.permute(2, 0, 1)
        s_v = s_v.permute(2, 0, 1)
        s_a = s_a.permute(2, 0, 1)

        c_l = c_l.permute(2, 0, 1)
        c_v = c_v.permute(2, 0, 1)
        c_a = c_a.permute(2, 0, 1)

        # enhancement (shared-space predictions)
        hs_l_low = c_l.transpose(0, 1).contiguous().view(x_l.size(0), -1)
        repr_l_low = self.proj1_l_low(hs_l_low)
        hs_proj_l_low = self.proj2_l_low(
            F.dropout(F.relu(repr_l_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_low += hs_l_low
        logits_l_low = self.out_layer_l_low(hs_proj_l_low)

        hs_v_low = c_v.transpose(0, 1).contiguous().view(x_v.size(0), -1)
        repr_v_low = self.proj1_v_low(hs_v_low)
        hs_proj_v_low = self.proj2_v_low(
            F.dropout(F.relu(repr_v_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_low += hs_v_low
        logits_v_low = self.out_layer_v_low(hs_proj_v_low)

        hs_a_low = c_a.transpose(0, 1).contiguous().view(x_a.size(0), -1)
        repr_a_low = self.proj1_a_low(hs_a_low)
        hs_proj_a_low = self.proj2_a_low(
            F.dropout(F.relu(repr_a_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_a_low(hs_proj_a_low)

        c_l_att = self.self_attentions_c_l(c_l)
        if type(c_l_att) == tuple:
            c_l_att = c_l_att[0]
        c_l_att = c_l_att[-1]

        c_v_att = self.self_attentions_c_v(c_v)
        if type(c_v_att) == tuple:
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]

        c_a_att = self.self_attentions_c_a(c_a)
        if type(c_a_att) == tuple:
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]

        c_fusion = torch.cat([c_l_att, c_v_att, c_a_att], dim=1)

        c_proj = self.proj2_c(
            F.dropout(F.relu(self.proj1_c(c_fusion), inplace=True), p=self.output_dropout,
                      training=self.training))
        c_proj += c_fusion
        logits_c = self.out_layer_c(c_proj)

        # LFA + complementary routing (CIG / DMGR) + contrastive anchor
        # c_pool carries the FULL shared sequences so the router can pool
        # token-level shared nodes (shared_mode='proto') instead of only the
        # three last-step summaries.
        c_pool = (c_l, c_v, c_a)
        lfa = self._lfa_branch(s_l, s_v, s_a, c_pool=c_pool)
        output = self._fuse_predict(lfa, c_fusion)

        res = {
            'origin_l': proj_x_l,
            'origin_v': proj_x_v,
            'origin_a': proj_x_a,
            's_l': s_l,
            's_v': s_v,
            's_a': s_a,
            'c_l': c_l,
            'c_v': c_v,
            'c_a': c_a,
            'c_pool': c_pool,
            'c_fusion': c_fusion,
            's_l_r': s_l_r,
            's_v_r': s_v_r,
            's_a_r': s_a_r,
            'recon_l': recon_l,
            'recon_v': recon_v,
            'recon_a': recon_a,
            'c_l_sim': c_l_sim,
            'c_v_sim': c_v_sim,
            'c_a_sim': c_a_sim,
            'logits_l_hetero': lfa['logits_l_high'],
            'logits_v_hetero': lfa['logits_v_high'],
            'logits_a_hetero': lfa['logits_a_high'],
            'logits_c': logits_c,
            'output_logit': output,
            # GCLF outputs
            'g_a': lfa['g_a'],
            'g_v': lfa['g_v'],
            'g_a_t': lfa['g_a_t'],
            'g_v_t': lfa['g_v_t'],
            'lang_anchor': lfa['lang_anchor'],
            'last_h_enh': lfa['last_h_enh'],
            'hs_proj_l_high': lfa['hs_proj_l_high'],
            'hs_proj_a_high': lfa['hs_proj_a_high'],
            'hs_proj_v_high': lfa['hs_proj_v_high'],
        }

        # counterfactual branch: swap V/A modality-specific features of
        # same-class samples and re-run the LFA (intervention in the
        # disentangled space).
        if self.use_counterfactual and self.training and cf_perm is not None:
            output_cf, lfa_cf = self.counterfactual_forward(res, cf_perm)
            res['output_logit_cf'] = output_cf
            res['lang_anchor_cf'] = lfa_cf['lang_anchor']
            res['g_a_cf'] = lfa_cf['g_a']
            res['g_v_cf'] = lfa_cf['g_v']

        # language-side counterfactual (方案C): erase language-specific tokens
        # and re-run the LFA with the A/V branches intact, so the model learns
        # to stay predictive when text is unreliable (MOSEI-friendly).
        if self.use_lang_cf and self.training:
            s_l_cf = self._mask_lang_features(s_l)
            lfa_lang_cf = self._lfa_branch(s_l_cf, s_v, s_a, c_pool=c_pool)
            output_lang_cf = self._fuse_predict(lfa_lang_cf, c_fusion)
            res['output_logit_lang_cf'] = output_lang_cf
            res['lang_anchor_lang_cf'] = lfa_lang_cf['lang_anchor']

        return res

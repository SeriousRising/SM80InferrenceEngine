//! 100% lossless MTP Tree Speculation topology, staging metadata, and exact verification
//! structures (`M <= 8`, DFS preorder, opt-in `default = false`).
//!
//! See `docs/rfc-mtp-tree-spec.md` for hardware roofline physics and exactness proofs.

use super::sample::{Proposal, Sampling, SlotSampler, verify_tree_step};

pub const MAX_TREE_NODES: usize = 8;
pub const MAX_TREE_DEPTH: usize = 8;
pub const MAX_TREE_CLOSED_BLOCKS: usize = 2;
pub const DEFAULT_TREE_BRANCH_THRESHOLD: f32 = 0.80;
/// Deep-context threshold matching Wave D13b (`--mtp-c1-deep-drafts`).
pub const TREE_DEEP_CONTEXT_THRESHOLD: usize = 32_768;

/// Named `M <= 8` speculative tree topologies (all canonicalized in DFS preorder).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpTreeTopology {
    /// Adaptive solo tree policy: uses per-slot acceptance EMA (`TreeAdaptiveEma`) in
    /// `BatchedMtpBackend` to keep high-acceptance and `>= 32k` deep-context rounds on
    /// `v14`'s linear single-graph path while switching low-acceptance `< 32k` rounds to
    /// `Fork5`.
    Adaptive,
    /// `5 + 2` asymmetric tree (`0 -> (1->2->3->4->5), (6->7)`), 4 draft steps, 1 GDN revisit.
    DeepAsym,
    /// `4 + 1 + 2` forked tree (`0 -> (1->(2->3->4), 5), (6->7)`), 3 draft steps, 2 GDN revisits.
    Fork2,
    /// `4 + 3` balanced 2-branch tree (`0 -> (1->2->3->4), (5->6->7)`), 3 draft steps, 1 GDN revisit.
    Bal2,
    /// `4 + 2 + 1` 3-way root tree (`0 -> (1->2->3->4), (5->6), (7)`), 3 draft steps, 2 GDN revisits.
    Wide3,
    /// `3 + 1 + 2 + 1` shallow wide tree (`0 -> (1->(2->3), 4), (5->6), (7)`), 2 draft steps, 3 GDN revisits.
    Bush,
    /// Compact `M = 5` tree (`0 -> (1->2->3), (4)`), 2 tiny `M = 1` frontier steps,
    /// 1 GDN revisit, staying inside the stream-fused HC fast path (`M <= 5`).
    Fork5,
    /// Linear `k = 7` chain (`0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7`), 0 GDN revisits.
    Chain,
}

impl Default for MtpTreeTopology {
    fn default() -> Self {
        Self::Adaptive
    }
}

impl MtpTreeTopology {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "adaptive" => Ok(Self::Adaptive),
            "deep-asym" | "deep_asym" | "5+2" => Ok(Self::DeepAsym),
            "fork2" | "4+1+2" => Ok(Self::Fork2),
            "bal2" | "4+3" => Ok(Self::Bal2),
            "wide3" | "4+2+1" => Ok(Self::Wide3),
            "bush" | "3+2+2" => Ok(Self::Bush),
            "fork5" | "3+1" => Ok(Self::Fork5),
            "chain" => Ok(Self::Chain),
            other => Err(format!(
                "invalid --mtp-tree-topology {other:?}: expected one of adaptive, deep-asym, fork2, bal2, wide3, bush, fork5, chain"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::DeepAsym => "deep-asym",
            Self::Fork2 => "fork2",
            Self::Bal2 => "bal2",
            Self::Wide3 => "wide3",
            Self::Bush => "bush",
            Self::Fork5 => "fork5",
            Self::Chain => "chain",
        }
    }
}

/// Opt-in configuration for MTP tree speculation (`default = false`, 0 B VRAM delta when off).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpTreeConfig {
    pub enabled: bool,
    pub topology: MtpTreeTopology,
    pub branch_threshold: f32,
    /// Opt-in Wave v16 (`--mtp-tree-single-graph`): draft `Fork5` via a single fused Layer-48
    /// chain graph (`draft_count = 3`) + host root-sibling draw instead of 3 eager steps.
    pub single_graph: bool,
    /// Opt-in Wave v16 (`--mtp-tree-deep-sampled`): allow adaptive `Fork5` tree drafting on
    /// sampled solo requests at deep context (`>= 32k`), keeping deep greedy on linear chains.
    pub deep_sampled: bool,
    /// Apply the target reply history to sampled Fork5 root proposal logits.
    pub proposal_presence: bool,
}

impl Default for MtpTreeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            topology: MtpTreeTopology::Adaptive,
            branch_threshold: DEFAULT_TREE_BRANCH_THRESHOLD,
            single_graph: false,
            deep_sampled: false,
            proposal_presence: false,
        }
    }
}

impl MtpTreeConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.branch_threshold.is_finite()
            || self.branch_threshold <= 0.0
            || self.branch_threshold > 1.0
        {
            return Err(format!(
                "--mtp-tree-branch-threshold must be finite and in (0.0, 1.0], got {}",
                self.branch_threshold
            ));
        }
        Ok(())
    }
}

/// Canonical DFS-preorder tree descriptor for `1 <= len <= 8` nodes.
///
/// Node `0` is always the root (the previous round's verified bonus token) with
/// `parent[0] = -1` and `depth[0] = 0`. Every non-root node `i` satisfies
/// `0 <= parent[i] < i` and `depth[i] = depth[parent[i]] + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TreeSpec {
    pub len: usize,
    pub parent: [i8; MAX_TREE_NODES],
    pub depth: [u8; MAX_TREE_NODES],
}

impl TreeSpec {
    /// Linear chain of `len` nodes (`1..=8`): `[-1, 0, 1, ..., len - 2]`.
    pub fn chain(len: usize) -> Self {
        assert!((1..=MAX_TREE_NODES).contains(&len));
        let mut parent = [-1i8; MAX_TREE_NODES];
        let mut depth = [0u8; MAX_TREE_NODES];
        for i in 1..len {
            parent[i] = (i - 1) as i8;
            depth[i] = i as u8;
        }
        Self { len, parent, depth }
    }

    /// Construct and validate a `TreeSpec` from a slice of parent pointers (`len in 1..=8`).
    pub fn from_parents(parents: &[i8]) -> Result<Self, String> {
        if parents.is_empty() || parents.len() > MAX_TREE_NODES {
            return Err(format!(
                "tree node count must be in 1..={MAX_TREE_NODES}, got {}",
                parents.len()
            ));
        }
        if parents[0] != -1 {
            return Err(format!(
                "tree root parent[0] must be -1, got {}",
                parents[0]
            ));
        }
        let mut parent = [-1i8; MAX_TREE_NODES];
        let mut depth = [0u8; MAX_TREE_NODES];
        parent[0] = -1;
        depth[0] = 0;
        for (i, &p) in parents.iter().enumerate().skip(1) {
            if p < 0 || (p as usize) >= i {
                return Err(format!(
                    "tree node {i} has non-topological parent {p} (must satisfy 0 <= parent < {i})"
                ));
            }
            let d = depth[p as usize] + 1;
            if d as usize >= MAX_TREE_DEPTH {
                return Err(format!(
                    "tree node {i} depth {d} exceeds max {}",
                    MAX_TREE_DEPTH - 1
                ));
            }
            parent[i] = p;
            depth[i] = d;
        }
        Ok(Self {
            len: parents.len(),
            parent,
            depth,
        })
    }

    /// Canonical DFS-preorder preset for a named topology.
    pub fn preset(topology: MtpTreeTopology) -> Self {
        let parents: &[i8] = match topology {
            MtpTreeTopology::DeepAsym => &[-1, 0, 1, 2, 3, 4, 0, 6],
            MtpTreeTopology::Fork2 | MtpTreeTopology::Adaptive => &[-1, 0, 1, 2, 3, 1, 0, 6],
            MtpTreeTopology::Bal2 => &[-1, 0, 1, 2, 3, 0, 5, 6],
            MtpTreeTopology::Wide3 => &[-1, 0, 1, 2, 3, 0, 5, 0],
            MtpTreeTopology::Bush => &[-1, 0, 1, 2, 1, 0, 5, 0],
            MtpTreeTopology::Fork5 => &[-1, 0, 1, 2, 0],
            MtpTreeTopology::Chain => &[-1, 0, 1, 2, 3, 4, 5, 6],
        };
        Self::from_parents(parents).expect("built-in tree preset must be valid")
    }

    /// Context-aware branching tree used once the rolling acceptance EMA enters the
    /// low-acceptance regime under `--mtp-tree-topology adaptive`:
    /// `Fork5` (`M = 5`, `[-1, 0, 1, 2, 0]`, `max_depth = 3`, 2 tiny `M = 1` frontier calls),
    /// which stays inside the `M <= 5` stream-fused HC fast path (`11.9 ms` verify, `1.51 ms` draft).
    pub fn select_for_adaptive_tree(_context_len: usize) -> Self {
        Self::preset(MtpTreeTopology::Fork5)
    }

    /// Choose the active `TreeSpec` for a round given root confidence and context length.
    ///
    /// Returns a linear chain (`is_linear_chain() == true`) when root top-1 confidence is high
    /// at short context so high-acceptance Greedy prompts stay on `v13`'s chain fast path.
    pub fn select_for_root(
        config: MtpTreeConfig,
        context_len: usize,
        root_top1_prob: f32,
        linear_drafts: usize,
    ) -> Self {
        let clamped_chain = (linear_drafts + 1).clamp(1, MAX_TREE_NODES);
        match config.topology {
            MtpTreeTopology::Adaptive => {
                let is_deep = context_len >= TREE_DEEP_CONTEXT_THRESHOLD;
                if !is_deep {
                    if root_top1_prob >= config.branch_threshold {
                        Self::chain(clamped_chain)
                    } else {
                        Self::preset(MtpTreeTopology::Fork2)
                    }
                } else if root_top1_prob >= config.branch_threshold {
                    Self::preset(MtpTreeTopology::DeepAsym)
                } else {
                    Self::preset(MtpTreeTopology::Bush)
                }
            }
            MtpTreeTopology::Chain => Self::chain(clamped_chain),
            other => Self::preset(other),
        }
    }

    /// Truncates the tree to at most `max_nodes` prefix nodes (preserving DFS validity).
    pub fn truncate(&self, max_nodes: usize) -> Self {
        let len = self.len.min(max_nodes).max(1);
        let mut parent = [-1i8; MAX_TREE_NODES];
        let mut depth = [0u8; MAX_TREE_NODES];
        parent[..len].copy_from_slice(&self.parent[..len]);
        depth[..len].copy_from_slice(&self.depth[..len]);
        Self { len, parent, depth }
    }

    pub fn is_linear_chain(&self) -> bool {
        (1..self.len).all(|i| self.parent[i] == (i - 1) as i8)
    }

    /// Number of contiguous primary-chain draft nodes `1..=k` with `parent[i] == i - 1`.
    /// Allows lossless fallback to batched linear-chain verify if concurrency rises mid-request.
    pub fn primary_chain_draft_len(&self) -> usize {
        let mut count = 0usize;
        for i in 1..self.len {
            if self.parent[i] == (i - 1) as i8 {
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    pub fn max_depth(&self) -> usize {
        self.depth[..self.len].iter().copied().max().unwrap_or(0) as usize
    }

    pub fn parents_slice(&self) -> &[i8] {
        &self.parent[..self.len]
    }

    pub fn parents_i32(&self) -> [i32; MAX_TREE_NODES] {
        let mut out = [-1i32; MAX_TREE_NODES];
        for i in 0..self.len {
            out[i] = i32::from(self.parent[i]);
        }
        out
    }

    /// Direct children of `node` in DFS/sibling order.
    pub fn children_of(&self, node: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for i in (node + 1)..self.len {
            if self.parent[i] == node as i8 {
                out.push(i);
            }
        }
        out
    }

    /// Ordered root-to-`node` path `[0, ..., node]`.
    pub fn path_to(&self, node: usize) -> Vec<usize> {
        assert!(node < self.len);
        let mut rev = Vec::with_capacity(self.depth[node] as usize + 1);
        let mut cur = node as i8;
        while cur >= 0 {
            rev.push(cur as usize);
            cur = self.parent[cur as usize];
        }
        rev.reverse();
        rev
    }

    /// Internal non-root nodes grouped by depth (`d = 1 .. max_depth`) that have children
    /// and therefore require Layer-48 frontier forward passes during parallel drafting.
    pub fn frontier_levels(&self) -> Vec<Vec<usize>> {
        let max_d = self.max_depth();
        if max_d <= 1 {
            return Vec::new();
        }
        let mut levels = Vec::new();
        for d in 1..max_d {
            let mut nodes = Vec::new();
            for i in 1..self.len {
                if self.depth[i] as usize == d && !self.children_of(i).is_empty() {
                    nodes.push(i);
                }
            }
            if !nodes.is_empty() {
                levels.push(nodes);
            }
        }
        levels
    }

    /// Precomputed `[M, 3]` GDN/QSA conv ancestors at distances `(3, 2, 1)`.
    /// Non-negative entries index step nodes; `-3, -2, -1` map to committed `prior[0, 1, 2]`.
    pub fn gdn_conv_ancestors(&self) -> [i32; MAX_TREE_NODES * 3] {
        let mut out = [-3i32; MAX_TREE_NODES * 3];
        for i in 0..self.len {
            let mut dist = [0i32; 3];
            let mut cur = self.parent[i];
            let mut past = 0i32;
            for slot in &mut dist {
                if cur >= 0 {
                    *slot = i32::from(cur);
                    cur = self.parent[cur as usize];
                } else {
                    past -= 1;
                    *slot = past;
                }
            }
            // Kernel order: [dist3, dist2, dist1].
            out[i * 3] = dist[2];
            out[i * 3 + 1] = dist[1];
            out[i * 3 + 2] = dist[0];
        }
        out
    }

    /// Precomputed `[M, 10]` PLE short-conv ancestors at distances `0..=9`.
    /// Non-negative entries index step nodes; `-1..-9` map to committed `ple.state[8..0]`.
    pub fn ple_ancestors(&self) -> [i32; MAX_TREE_NODES * 10] {
        let mut out = [-9i32; MAX_TREE_NODES * 10];
        for i in 0..self.len {
            let mut cur = i as i8;
            let mut past = 0i32;
            for d in 0..10 {
                if cur >= 0 {
                    out[i * 10 + d] = i32::from(cur);
                    cur = self.parent[cur as usize];
                } else {
                    past -= 1;
                    out[i * 10 + d] = past;
                }
            }
        }
        out
    }

    /// RoPE positions `base_len + depth[i]` and physical cache positions `base_len + i`.
    pub fn qsa_positions(&self, base_len: i32) -> ([i32; MAX_TREE_NODES], [i32; MAX_TREE_NODES]) {
        let mut rope = [base_len; MAX_TREE_NODES];
        let mut cache = [base_len; MAX_TREE_NODES];
        for i in 0..self.len {
            rope[i] = base_len + i32::from(self.depth[i]);
            cache[i] = base_len + i as i32;
        }
        (rope, cache)
    }

    /// Precomputed `[M, 8]` physical cache slots along each node's ancestor path:
    /// `out[i * 8 + d] = base_len + ancestor_of_i_at_depth_d`.
    pub fn qsa_path_slots(&self, base_len: i32) -> [i32; MAX_TREE_NODES * MAX_TREE_DEPTH] {
        let mut out = [base_len; MAX_TREE_NODES * MAX_TREE_DEPTH];
        for i in 0..self.len {
            let path = self.path_to(i);
            for (d, &node) in path.iter().enumerate() {
                out[i * MAX_TREE_DEPTH + d] = base_len + node as i32;
            }
        }
        out
    }

    /// Precomputed `[M, 2]` tree-closed compressed block descriptors `(closed_nodes, closed_blocks)`.
    /// For each node `i`, finds up to 2 ancestor-or-self nodes `a` where `(base_len + depth[a] + 1) % 4 == 0`,
    /// recording `closed_node = a` and `logical_blk = (base_len + depth[a]) / 4` (`-1` padded).
    pub fn qsa_closed_blocks(
        &self,
        base_len: i32,
    ) -> (
        [i32; MAX_TREE_NODES * MAX_TREE_CLOSED_BLOCKS],
        [i32; MAX_TREE_NODES * MAX_TREE_CLOSED_BLOCKS],
    ) {
        let mut nodes = [-1i32; MAX_TREE_NODES * MAX_TREE_CLOSED_BLOCKS];
        let mut blocks = [-1i32; MAX_TREE_NODES * MAX_TREE_CLOSED_BLOCKS];
        for i in 0..self.len {
            let path = self.path_to(i);
            let mut slot = 0usize;
            for &anc in &path {
                let rope_pos = base_len + i32::from(self.depth[anc]);
                if (rope_pos + 1) % 4 == 0 {
                    debug_assert!(slot < MAX_TREE_CLOSED_BLOCKS);
                    if slot < MAX_TREE_CLOSED_BLOCKS {
                        nodes[i * MAX_TREE_CLOSED_BLOCKS + slot] = anc as i32;
                        blocks[i * MAX_TREE_CLOSED_BLOCKS + slot] = rope_pos / 4;
                        slot += 1;
                    }
                }
            }
        }
        (nodes, blocks)
    }

    /// Per-node ancestor bitmask (`bit k == 1` iff `k` is an ancestor of `i` or `k == i`).
    pub fn presence_anc_masks(&self) -> [u32; MAX_TREE_NODES] {
        let mut out = [0u32; MAX_TREE_NODES];
        for i in 0..self.len {
            let mut mask = 0u32;
            for anc in self.path_to(i) {
                mask |= 1u32 << anc;
            }
            out[i] = mask;
        }
        out
    }

    /// Pack an accepted path `[0, n_1, ..., n_a]` into 4-bit nibbles for `qsa_tree_commit_compact_cuda`.
    pub fn pack_path(path: &[usize]) -> u64 {
        assert!(!path.is_empty() && path.len() <= MAX_TREE_DEPTH);
        let mut packed = 0u64;
        for (k, &node) in path.iter().enumerate() {
            assert!(node < MAX_TREE_NODES);
            assert!(
                node >= k,
                "accepted path must be in topological order (node {node} < {k})"
            );
            packed |= (node as u64 & 0xF) << (4 * k);
        }
        packed
    }
}

/// Draft proposals for every non-root node in a speculative tree (`proposals[i]` corresponds to
/// node `i`, with `proposals[0] == None` for the already-emitted root token).
#[derive(Clone, Debug)]
pub struct TreeProposals {
    pub tree: TreeSpec,
    /// `proposals.len() == tree.len`; `proposals[0]` is `None`, `proposals[i]` for `i >= 1`
    /// holds the exact conditional distribution `q^{(j)}` used to sample node `i`.
    pub proposals: Vec<Option<Proposal>>,
}

/// Result of lossless greedy or sampled tree verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Final accepted node index in `0..tree.len` (selects GDN recurrent/conv and PLE snapshot).
    pub accepted_node: usize,
    /// Ordered node indices `[0, n_1, ..., accepted_node]` (length = `accepted_drafts + 1`).
    pub accepted_path: Vec<usize>,
    /// Tokens committed along `accepted_path` (`[step_tokens[0], step_tokens[n_1], ...]`).
    pub committed_tokens: Vec<i32>,
    /// Newly emitted reply tokens (`[step_tokens[n_1], ..., step_tokens[n_a], bonus]`),
    /// length = `accepted_drafts + 1` (`1..=max_depth + 1`).
    pub emitted_tokens: Vec<i32>,
    /// Number of accepted draft tokens (`accepted_path.len() - 1`).
    pub accepted_drafts: usize,
}

/// Exact bit-exact greedy tree verification (`temperature == 0.0`).
pub fn verify_tree_greedy(
    tree: &TreeSpec,
    step_tokens: &[i32],
    target_argmax: &[i32],
) -> TreeVerifyOutcome {
    assert_eq!(step_tokens.len(), tree.len);
    assert_eq!(target_argmax.len(), tree.len);

    let mut cur = 0usize;
    let mut accepted_path = vec![0usize];
    let mut committed_tokens = vec![step_tokens[0]];
    let mut emitted_tokens = Vec::with_capacity(tree.max_depth() + 1);

    loop {
        let target_tok = target_argmax[cur];
        let matched = tree
            .children_of(cur)
            .into_iter()
            .find(|&child| step_tokens[child] == target_tok);
        if let Some(child) = matched {
            cur = child;
            accepted_path.push(child);
            committed_tokens.push(target_tok);
            emitted_tokens.push(target_tok);
        } else {
            emitted_tokens.push(target_tok);
            break;
        }
    }

    let accepted_drafts = accepted_path.len() - 1;
    TreeVerifyOutcome {
        accepted_node: cur,
        accepted_path,
        committed_tokens,
        emitted_tokens,
        accepted_drafts,
    }
}

/// Exact 100% lossless sampled (or greedy) tree verification using Without-Replacement
/// Sequential Residual Rejection Sampling and branch-isolated `presence_penalty` / history counts.
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_sampled(
    tree: &TreeSpec,
    step_tokens: &[i32],
    base_position: u64,
    logits: &[f32],
    ids: &[i32],
    argmax: &[i32],
    topk_stride: usize,
    proposals: Option<&TreeProposals>,
    sampler: &SlotSampler,
    presence_already_applied: bool,
) -> TreeVerifyOutcome {
    assert_eq!(step_tokens.len(), tree.len);
    assert_eq!(argmax.len(), tree.len);
    let sampling = sampler.sampling();
    if sampling.is_greedy() {
        return verify_tree_greedy(tree, step_tokens, argmax);
    }

    let mut cur = 0usize;
    let mut accepted_path = vec![0usize];
    let mut committed_tokens = vec![step_tokens[0]];
    let mut emitted_tokens = Vec::with_capacity(tree.max_depth() + 1);

    loop {
        let depth = usize::from(tree.depth[cur]);
        let token_pos = base_position + depth as u64 + 1;
        let row_logits = &logits[cur * topk_stride..(cur + 1) * topk_stride];
        let row_ids = &ids[cur * topk_stride..(cur + 1) * topk_stride];
        let children = tree.children_of(cur);

        let child_props: Vec<(usize, &Proposal)> = if let Some(tp) = proposals {
            if tp.tree == *tree && tp.proposals.len() == tree.len {
                children
                    .iter()
                    .filter_map(|&c| {
                        tp.proposals[c].as_ref().and_then(|p| {
                            if p.token == step_tokens[c] && p.position == token_pos {
                                Some((c, p))
                            } else {
                                None
                            }
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let effective_sampling = if presence_already_applied {
            Sampling {
                presence_penalty: 0.0,
                ..*sampling
            }
        } else {
            *sampling
        };

        let (accepted_child, chosen_tok) = verify_tree_step(
            row_logits,
            row_ids,
            argmax[cur],
            &effective_sampling,
            token_pos,
            |id| sampler.count_with_ancestor_prefix(id, base_position, &committed_tokens),
            &child_props,
        );

        if let Some(child) = accepted_child {
            cur = child;
            accepted_path.push(child);
            committed_tokens.push(chosen_tok);
            emitted_tokens.push(chosen_tok);
        } else {
            // Even without proposals (e.g., draft-sampling off), check if drawn token matches a child.
            let fallback_match = if child_props.is_empty() {
                children
                    .into_iter()
                    .find(|&child| step_tokens[child] == chosen_tok)
            } else {
                None
            };
            if let Some(child) = fallback_match {
                cur = child;
                accepted_path.push(child);
                committed_tokens.push(chosen_tok);
                emitted_tokens.push(chosen_tok);
            } else {
                emitted_tokens.push(chosen_tok);
                break;
            }
        }
    }

    let accepted_drafts = accepted_path.len() - 1;
    TreeVerifyOutcome {
        accepted_node: cur,
        accepted_path,
        committed_tokens,
        emitted_tokens,
        accepted_drafts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::sample::{self, Sampling, SlotSampler, draft_tree_children};

    #[test]
    fn tree_presets_are_valid_dfs_preorder() {
        for topo in [
            MtpTreeTopology::Adaptive,
            MtpTreeTopology::DeepAsym,
            MtpTreeTopology::Fork2,
            MtpTreeTopology::Bal2,
            MtpTreeTopology::Wide3,
            MtpTreeTopology::Bush,
            MtpTreeTopology::Chain,
        ] {
            let tree = TreeSpec::preset(topo);
            assert_eq!(tree.len, MAX_TREE_NODES);
            assert_eq!(tree.parent[0], -1);
            assert_eq!(tree.depth[0], 0);
            for i in 1..tree.len {
                assert!(tree.parent[i] >= 0 && (tree.parent[i] as usize) < i);
                assert_eq!(tree.depth[i], tree.depth[tree.parent[i] as usize] + 1);
            }
            // Verify path_to and pack_path on every node
            for n in 0..tree.len {
                let path = tree.path_to(n);
                assert_eq!(path[0], 0);
                assert_eq!(*path.last().unwrap(), n);
                let packed = TreeSpec::pack_path(&path);
                for (k, &node) in path.iter().enumerate() {
                    assert_eq!(((packed >> (4 * k)) & 0xF) as usize, node);
                }
            }
        }
    }

    #[test]
    fn adaptive_selection_preserves_chain_on_high_confidence_short() {
        let cfg = MtpTreeConfig {
            enabled: true,
            topology: MtpTreeTopology::Adaptive,
            branch_threshold: 0.80,
            ..MtpTreeConfig::default()
        };
        let short_hi = TreeSpec::select_for_root(cfg, 128, 0.92, 7);
        assert!(short_hi.is_linear_chain());
        assert_eq!(short_hi.len, 8);

        let short_lo = TreeSpec::select_for_root(cfg, 128, 0.55, 7);
        assert!(!short_lo.is_linear_chain());
        assert_eq!(short_lo, TreeSpec::preset(MtpTreeTopology::Fork2));

        let deep_hi = TreeSpec::select_for_root(cfg, 170_000, 0.90, 4);
        assert_eq!(deep_hi, TreeSpec::preset(MtpTreeTopology::DeepAsym));

        let deep_lo = TreeSpec::select_for_root(cfg, 170_000, 0.55, 4);
        assert_eq!(deep_lo, TreeSpec::preset(MtpTreeTopology::Bush));
    }

    #[test]
    fn greedy_tree_verify_accepts_secondary_branch_and_emits_bonus() {
        let tree = TreeSpec::preset(MtpTreeTopology::Fork2); // 0 -> (1->(2->3->4), 5), (6->7)
        let tokens = [10, 11, 12, 13, 14, 15, 21, 22];
        // Root 0 prefers 21 (node 6), node 6 prefers 22 (node 7), node 7 emits bonus 99.
        let argmax = [21, 12, 13, 14, 100, 101, 22, 99];
        let out = verify_tree_greedy(&tree, &tokens, &argmax);
        assert_eq!(out.accepted_node, 7);
        assert_eq!(out.accepted_path, vec![0, 6, 7]);
        assert_eq!(out.committed_tokens, vec![10, 21, 22]);
        assert_eq!(out.emitted_tokens, vec![21, 22, 99]);
        assert_eq!(out.accepted_drafts, 2);
    }

    #[test]
    fn sampled_tree_verify_matches_linear_chain_bit_for_bit_at_fanout_one() {
        let tree = TreeSpec::chain(5);
        let sampling = Sampling {
            temperature: 0.7,
            top_k: 4,
            top_p: 0.95,
            presence_penalty: 1.5,
            seed: 4242,
            ..Sampling::GREEDY
        };
        let mut sampler = SlotSampler::new(sampling, 0);
        sampler.commit(&[100, 101], 0);
        let base_pos = 10u64;
        let ids_row = [100i32, 101, 102, 103];
        let draft_logits = [2.4f32, 2.1, 1.5, 0.8];
        let target_logits = [1.8f32, 2.5, 1.9, 1.2];

        // Draft chain via tree helper vs single-chain sample::draft
        let mut step_tokens = vec![101i32];
        let mut proposals_tree = vec![None];
        let mut proposals_chain = Vec::new();
        for d in 0..4 {
            let pos = base_pos + d as u64 + 1;
            let p_chain = sample::draft(&draft_logits, &ids_row, &sampling, pos).unwrap();
            let p_tree = draft_tree_children(&draft_logits, &ids_row, &sampling, pos, 1);
            assert_eq!(p_tree.len(), 1);
            assert_eq!(p_tree[0].token, p_chain.token);
            assert_eq!(p_tree[0].q, p_chain.q);
            step_tokens.push(p_chain.token);
            proposals_tree.push(Some(p_tree[0].clone()));
            proposals_chain.push(p_chain);
        }

        let mut logits_all = Vec::new();
        let mut ids_all = Vec::new();
        let mut argmax_all = Vec::new();
        for _ in 0..5 {
            logits_all.extend_from_slice(&target_logits);
            logits_all.resize(
                logits_all.len() + (sample::TOP_K_MAX - 4),
                f32::NEG_INFINITY,
            );
            ids_all.extend_from_slice(&ids_row);
            ids_all.resize(ids_all.len() + (sample::TOP_K_MAX - 4), 0);
            argmax_all.push(101);
        }

        let tp = TreeProposals {
            tree,
            proposals: proposals_tree,
        };
        let tree_out = verify_tree_sampled(
            &tree,
            &step_tokens,
            base_pos,
            &logits_all,
            &ids_all,
            &argmax_all,
            sample::TOP_K_MAX,
            Some(&tp),
            &sampler,
            false,
        );

        let mut chain_sampler = SlotSampler::new(sampling, 0);
        chain_sampler.commit(&[100, 101], 0);
        chain_sampler.set_proposals(proposals_chain);
        let step_tokens_i64: Vec<i64> = step_tokens.iter().map(|&t| i64::from(t)).collect();
        let chain_rows = chain_sampler.rows(
            &logits_all,
            &ids_all,
            &argmax_all,
            &step_tokens_i64,
            base_pos,
            0,
        );
        let mut chain_accepted = 0usize;
        while chain_accepted < 4 && step_tokens[chain_accepted + 1] == chain_rows[chain_accepted] {
            chain_accepted += 1;
        }
        let mut chain_emitted = step_tokens[1..=chain_accepted].to_vec();
        chain_emitted.push(chain_rows[chain_accepted]);

        assert_eq!(tree_out.accepted_drafts, chain_accepted);
        assert_eq!(tree_out.emitted_tokens, chain_emitted);
    }

    #[test]
    fn sampled_tree_verify_is_statistically_lossless_on_branching_tree() {
        let tree = TreeSpec::preset(MtpTreeTopology::Wide3); // 3 children at root: nodes 1, 5, 7
        let ids = [10i32, 20, 30, 40, 50, 60];
        let target_logits = [1.2f32, 1.9, 1.1, 0.7, 0.3, -0.2];
        let draft_logits = [2.1f32, 1.0, 1.1, 0.5, 0.2, -0.3];
        let sampling_base = Sampling {
            temperature: 0.8,
            top_k: 6,
            top_p: 1.0,
            presence_penalty: 0.0,
            seed: 0,
            ..Sampling::GREEDY
        };

        // Exact target distribution p
        let top = 1.9f64;
        let raw: Vec<f64> = target_logits
            .iter()
            .map(|&l| ((f64::from(l) - top) / 0.8).exp())
            .collect();
        let sum: f64 = raw.iter().sum();
        let exact_p: Vec<f64> = raw.iter().map(|&w| w / sum).collect();

        let n_trials = 60_000usize;
        let mut counts = [0usize; 6];
        let mut accepted_root_child = 0usize;

        let mut accepted_b1 = 0usize;
        for trial in 0..n_trials {
            let sampling = Sampling {
                seed: trial as u64 + 1,
                ..sampling_base
            };
            let props = draft_tree_children(&draft_logits, &ids, &sampling, 1, 3);
            let child_refs: Vec<(usize, &Proposal)> = props
                .iter()
                .enumerate()
                .map(|(idx, p)| (idx + 1, p))
                .collect();
            let (acc, tok) =
                verify_tree_step(&target_logits, &ids, 20, &sampling, 1, |_| 0, &child_refs);
            if acc.is_some() {
                accepted_root_child += 1;
            }
            let (acc1, _) = verify_tree_step(
                &target_logits,
                &ids,
                20,
                &sampling,
                1,
                |_| 0,
                &child_refs[..1],
            );
            if acc1.is_some() {
                accepted_b1 += 1;
            }
            let pos = ids.iter().position(|&id| id == tok).unwrap();
            counts[pos] += 1;
        }

        let tv: f64 = 0.5
            * counts
                .iter()
                .enumerate()
                .map(|(i, &c)| (c as f64 / n_trials as f64 - exact_p[i]).abs())
                .sum::<f64>();
        assert!(
            tv < 0.008,
            "3-way tree rejection TV distance {tv:.5} exceeded lossless tolerance"
        );
        let rate_b3 = accepted_root_child as f64 / n_trials as f64;
        let rate_b1 = accepted_b1 as f64 / n_trials as f64;
        assert!(
            rate_b3 > rate_b1 + 0.15,
            "expected 3-way tree acceptance ({rate_b3:.4}) to exceed single-chain ({rate_b1:.4}) by >15%"
        );
        // Ensure tree metadata helpers work cleanly on Wide3
        assert_eq!(tree.children_of(0), vec![1, 5, 7]);
        assert_eq!(tree.frontier_levels(), vec![vec![1, 5], vec![2], vec![3]]);
    }

    #[test]
    fn fork5_preset_and_adaptive_selection_stay_within_m5() {
        let fork5 = TreeSpec::preset(MtpTreeTopology::Fork5);
        assert_eq!(fork5.len, 5);
        assert_eq!(fork5.max_depth(), 3);
        assert_eq!(fork5.primary_chain_draft_len(), 3);
        assert_eq!(fork5.children_of(0), vec![1, 4]);
        assert_eq!(fork5.frontier_levels(), vec![vec![1], vec![2]]);
        assert_eq!(TreeSpec::select_for_adaptive_tree(1024), fork5);
        assert_eq!(
            MtpTreeTopology::parse("fork5").unwrap(),
            MtpTreeTopology::Fork5
        );
        assert_eq!(MtpTreeTopology::Fork5.as_str(), "fork5");
    }
}

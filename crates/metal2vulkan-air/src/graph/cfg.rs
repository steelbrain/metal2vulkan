//! [`Cfg`]: the frozen CSR form of a [`Graph`], with predecessors, DFS numbering, and RPO.

use std::marker::PhantomData;

use super::{invariant, ix, metered, table, tables, to_u32, Graph, Ledger, NodeId, Work, NONE};
use crate::budget::Meter;
use crate::error::Error;

/// The tables of [`Cfg::nodes`]. Node -> where its successors start, one past the last node's end.
const SUCC_START: usize = 0;
/// Node -> where its predecessors start, one past the last node's end.
const PRED_START: usize = 1;
/// Node -> DFS preorder number, `NONE` when unreachable.
const PRE: usize = 2;
/// Preorder number -> node.
const ORDER: usize = 3;
/// Preorder number -> preorder number of the DFS-tree parent (`NONE` for the entry).
const DFS_PARENT: usize = 4;
/// Preorder number -> one past the last preorder number of its DFS subtree.
const SUBTREE_END: usize = 5;
/// The reachable nodes in reverse postorder.
const RPO: usize = 6;
/// Node -> index in [`RPO`], `NONE` when unreachable.
const RPO_NUMBER: usize = 7;
/// How many tables there are.
const TABLES: usize = 8;

/// A frozen control-flow graph: successors and predecessors in compressed (CSR) arrays, plus the
/// facts of one iterative depth-first search from the entry.
///
/// The DFS visits successors in [`Graph::successors`] order. It yields:
///
/// - the **preorder** numbering of reachable nodes (`0` is the entry) with the DFS-tree parent
///   and the subtree interval of every node (`b` is a DFS descendant of `a` iff
///   `pre(a) <= pre(b) < end(a)`), used by the dominator and loop algorithms;
/// - the **reverse postorder** of reachable nodes.
///
/// Predecessors of a node are listed by ascending source node, each source repeated once per
/// parallel edge. Unreachable nodes keep their edges (they are part of the graph), but have no
/// DFS or RPO number.
#[derive(Clone, Debug)]
pub struct Cfg<N> {
    entry: u32,
    /// The number of nodes, reachable or not.
    count: usize,
    /// The number of nodes reachable from the entry.
    reachable: usize,
    /// The tables a node, a preorder number, or a reverse postorder number indexes
    /// ([`SUCC_START`] and those after it), each of `count + 1` entries.
    nodes: Vec<u32>,
    /// The successors of every node, then as many predecessors.
    edges: Vec<u32>,
    ledger_bytes: usize,
    node: PhantomData<fn() -> N>,
}

impl<N: NodeId> Cfg<N> {
    /// Freeze `graph` and run the DFS. O(n + e) work and memory.
    /// On error nothing stays charged to `meter`'s ledger.
    pub fn build<G: Graph<Node = N>>(graph: &G, meter: &mut Meter) -> Result<Cfg<N>, Error> {
        metered(meter, |meter, keep, scratch| {
            Self::build_in(graph, meter, keep, scratch)
        })
    }

    fn build_in<G: Graph<Node = N>>(
        graph: &G,
        meter: &mut Meter,
        keep: &mut Ledger,
        scratch: &mut Ledger,
    ) -> Result<Cfg<N>, Error> {
        let mut work = Work::new();

        let count = graph.node_count();
        if count == 0 {
            return Err(invariant("graph has no nodes"));
        }
        let n = to_u32(count, "node count")?;
        let entry = graph.entry().node_index();
        if entry >= n {
            return Err(invariant(format!(
                "entry {entry} is not below the node count {n}"
            )));
        }

        // Successor CSR: count, then fill, refusing a graph whose successors change.
        let stride = count + 1;
        let mut nodes = keep.filled(meter, stride.saturating_mul(TABLES), 0u32)?;
        let [succ_start, pred_start, pre, order, dfs_parent, subtree_end, rpo, rpo_number] =
            tables::<TABLES>(&mut nodes, stride);
        let mut total: u32 = 0;
        for v in 0..n {
            let mut degree: u32 = 0;
            for s in graph.successors(N::from_node_index(v)) {
                let s = s.node_index();
                if s >= n {
                    return Err(invariant(format!(
                        "successor {s} of node {v} is not below the node count {n}"
                    )));
                }
                degree = degree
                    .checked_add(1)
                    .ok_or_else(|| invariant("out-degree exceeds u32"))?;
                work.step(meter, 1)?;
            }
            total = total
                .checked_add(degree)
                .filter(|&t| t != NONE)
                .ok_or_else(|| invariant("edge count exceeds the u32 graph index space"))?;
            succ_start[ix(v) + 1] = total;
            work.step(meter, 1)?;
        }
        let mut edges = keep.filled(meter, ix(total).saturating_mul(2), 0u32)?;
        let (succ, pred) = edges.split_at_mut(ix(total));
        let mut at = 0usize;
        for v in 0..n {
            let end = ix(succ_start[ix(v) + 1]);
            for s in graph.successors(N::from_node_index(v)) {
                if at >= end {
                    return Err(invariant(format!(
                        "successors of node {v} changed between calls"
                    )));
                }
                succ[at] = s.node_index();
                at += 1;
                work.step(meter, 1)?;
            }
            if at != end {
                return Err(invariant(format!(
                    "successors of node {v} changed between calls"
                )));
            }
        }

        // Predecessor CSR by counting sort over sources (ascending source order).
        for &s in succ.iter() {
            pred_start[ix(s) + 1] += 1;
        }
        for v in 0..count {
            pred_start[v + 1] += pred_start[v];
        }
        let mut cursor = scratch.filled(meter, count, 0u32)?;
        cursor.copy_from_slice(&pred_start[..count]);
        for v in 0..n {
            for &s in &succ[ix(succ_start[ix(v)])..ix(succ_start[ix(v) + 1])] {
                let at = &mut cursor[ix(s)];
                pred[ix(*at)] = v;
                *at += 1;
                work.step(meter, 1)?;
            }
        }

        // Iterative DFS: preorder, DFS parents, subtree intervals, postorder.
        pre.fill(NONE);
        rpo_number.fill(NONE);
        let mut stack = scratch.with_capacity::<(u32, u32)>(meter, count)?;

        // How many nodes the search has entered and left.
        let (mut entered, mut left) = (1usize, 0usize);
        pre[ix(entry)] = 0;
        order[0] = entry;
        dfs_parent[0] = NONE;
        stack.push((entry, succ_start[ix(entry)]));
        while let Some(top) = stack.last_mut() {
            let (v, at) = *top;
            if at < succ_start[ix(v) + 1] {
                top.1 += 1;
                let w = succ[ix(at)];
                if pre[ix(w)] == NONE {
                    pre[ix(w)] = to_u32(entered, "preorder number")?;
                    order[entered] = w;
                    dfs_parent[entered] = pre[ix(v)];
                    entered += 1;
                    stack.push((w, succ_start[ix(w)]));
                }
            } else {
                stack.pop();
                subtree_end[ix(pre[ix(v)])] = to_u32(entered, "preorder number")?;
                rpo[left] = v;
                left += 1;
            }
            work.step(meter, 1)?;
        }
        rpo[..left].reverse();
        for (i, &v) in rpo[..left].iter().enumerate() {
            rpo_number[ix(v)] = to_u32(i, "RPO number")?;
        }

        drop(stack);
        drop(cursor);
        work.finish(meter)?;
        Ok(Cfg {
            entry,
            count,
            reachable: entered,
            nodes,
            edges,
            ledger_bytes: keep.bytes,
            node: PhantomData,
        })
    }

    /// Table `k` of the nodes, its first `len` entries.
    fn table(&self, k: usize, len: usize) -> &[u32] {
        table(&self.nodes, self.count + 1, k, len)
    }

    /// The entry node.
    pub fn entry(&self) -> N {
        N::from_node_index(self.entry)
    }

    /// The number of nodes, reachable or not.
    pub fn node_count(&self) -> usize {
        self.count
    }

    /// The number of edges, parallel edges counted separately.
    #[cfg(test)]
    pub fn edge_count(&self) -> usize {
        self.edges.len() / 2
    }

    /// The number of nodes reachable from the entry.
    pub fn reachable_count(&self) -> usize {
        self.reachable
    }

    /// The successors of `node`, in branch order, with duplicates.
    pub fn successors(&self, node: N) -> impl ExactSizeIterator<Item = N> + '_ {
        self.succ_raw(node.node_index())
            .iter()
            .map(|&s| N::from_node_index(s))
    }

    /// The predecessors of `node` (reachable or not), by ascending source, once per edge.
    pub fn predecessors(&self, node: N) -> impl ExactSizeIterator<Item = N> + '_ {
        self.pred_raw(node.node_index())
            .iter()
            .map(|&p| N::from_node_index(p))
    }

    /// Whether `node` is reachable from the entry.
    pub fn is_reachable(&self, node: N) -> bool {
        self.pre_raw()[ix(node.node_index())] != NONE
    }

    /// Reachable nodes in reverse postorder (the entry first).
    pub fn rpo(&self) -> impl ExactSizeIterator<Item = N> + '_ {
        self.table(RPO, self.reachable)
            .iter()
            .map(|&v| N::from_node_index(v))
    }

    /// The position of `node` in [`Cfg::rpo`], or `None` when it is unreachable.
    pub fn rpo_number(&self, node: N) -> Option<u32> {
        Some(self.table(RPO_NUMBER, self.count)[ix(node.node_index())]).filter(|&r| r != NONE)
    }

    /// Reachable nodes in DFS preorder (the entry first).
    pub fn preorder(&self) -> impl ExactSizeIterator<Item = N> + '_ {
        self.order_raw().iter().map(|&v| N::from_node_index(v))
    }

    /// The DFS preorder number of `node`, or `None` when it is unreachable.
    #[cfg(test)]
    pub fn preorder_number(&self, node: N) -> Option<u32> {
        Some(self.pre_raw()[ix(node.node_index())]).filter(|&p| p != NONE)
    }

    /// The parent of `node` in the DFS tree (`None` for the entry and unreachable nodes).
    #[cfg(test)]
    pub fn dfs_parent(&self, node: N) -> Option<N> {
        let p = self.pre_raw()[ix(node.node_index())];
        if p == NONE {
            return None;
        }
        let parent = self.dfs_parent_raw()[ix(p)];
        (parent != NONE).then(|| N::from_node_index(self.order_raw()[ix(parent)]))
    }

    /// Whether `ancestor` is `node` or a proper ancestor of it in the DFS tree. False when either
    /// is unreachable.
    pub fn is_dfs_ancestor(&self, ancestor: N, node: N) -> bool {
        let a = self.pre_raw()[ix(ancestor.node_index())];
        let b = self.pre_raw()[ix(node.node_index())];
        a != NONE && b != NONE && a <= b && b < self.subtree_end_raw()[ix(a)]
    }

    /// Whether the edge `from -> to` is retreating: both reachable and `to` a DFS ancestor of
    /// `from` (self-loops included). In a reducible graph these are exactly the back edges.
    pub fn is_retreating(&self, from: N, to: N) -> bool {
        self.is_dfs_ancestor(to, from)
    }

    /// Bytes this structure keeps charged to the ledger it was built under.
    pub fn ledger_bytes(&self) -> usize {
        self.ledger_bytes
    }

    // Raw accessors for the other algorithms of this module.

    pub(super) fn succ_raw(&self, v: u32) -> &[u32] {
        let start = self.table(SUCC_START, self.count + 1);
        &self.edges[ix(start[ix(v)])..ix(start[ix(v) + 1])]
    }

    pub(super) fn pred_raw(&self, v: u32) -> &[u32] {
        let start = self.table(PRED_START, self.count + 1);
        let pred = &self.edges[self.edges.len() / 2..];
        &pred[ix(start[ix(v)])..ix(start[ix(v) + 1])]
    }

    pub(super) fn entry_raw(&self) -> u32 {
        self.entry
    }

    /// Node -> preorder number (`NONE` if unreachable).
    pub(super) fn pre_raw(&self) -> &[u32] {
        self.table(PRE, self.count)
    }

    /// Preorder number -> node.
    pub(super) fn order_raw(&self) -> &[u32] {
        self.table(ORDER, self.reachable)
    }

    /// Preorder number -> parent preorder number (`NONE` for the entry).
    pub(super) fn dfs_parent_raw(&self) -> &[u32] {
        self.table(DFS_PARENT, self.reachable)
    }

    /// Preorder number -> end of its DFS subtree interval.
    pub(super) fn subtree_end_raw(&self) -> &[u32] {
        self.table(SUBTREE_END, self.reachable)
    }
}

impl<N: NodeId> Graph for Cfg<N> {
    type Node = N;

    fn node_count(&self) -> usize {
        Cfg::node_count(self)
    }

    fn entry(&self) -> N {
        Cfg::entry(self)
    }

    fn successors(&self, node: N) -> impl Iterator<Item = N> + '_ {
        Cfg::successors(self, node)
    }
}

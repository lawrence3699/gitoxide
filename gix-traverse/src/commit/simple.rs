use std::{cmp::Reverse, collections::VecDeque};

use super::{Info, ParentIds, Parents};
use gix_date::SecondsSinceUnixEpoch;
use gix_hash::ObjectId;
use gix_object::FindExt;
use smallvec::SmallVec;

#[derive(Default, Debug, Copy, Clone)]
/// The order with which to prioritize the search.
pub enum CommitTimeOrder {
    #[default]
    /// Sort commits by newest first.
    NewestFirst,
    /// Sort commits by oldest first.
    #[doc(alias = "Sort::REVERSE", alias = "git2")]
    OldestFirst,
}

/// Specify how to sort commits during a [simple](super::Simple) traversal.
///
/// ### Sample History
///
/// The following history will be referred to for explaining how the sort order works, with the number denoting the commit timestamp
/// (*their X-alignment doesn't matter*).
///
/// ```text
/// ---1----2----4----7 <- second parent of 8
///     \              \
///      3----5----6----8---
/// ```
#[derive(Default, Debug, Copy, Clone)]
pub enum Sorting {
    /// Commits are sorted as they are mentioned in the commit graph.
    ///
    /// In the *sample history* the order would be `8, 6, 7, 5, 4, 3, 2, 1`.
    ///
    /// ### Note
    ///
    /// This is not to be confused with `git log/rev-list --topo-order`, which is notably different from
    /// as it avoids overlapping branches.
    #[default]
    BreadthFirst,
    /// Commits are sorted by their commit time in the order specified, either newest or oldest first.
    ///
    /// The sorting applies to all currently queued commit ids and thus is full.
    ///
    /// In the *sample history* the order would be `8, 7, 6, 5, 4, 3, 2, 1` for [`NewestFirst`](CommitTimeOrder::NewestFirst),
    /// or `1, 2, 3, 4, 5, 6, 7, 8` for [`OldestFirst`](CommitTimeOrder::OldestFirst).
    ///
    /// # Performance
    ///
    /// This mode benefits greatly from having an object_cache in `find()`
    /// to avoid having to lookup each commit twice.
    ByCommitTime(CommitTimeOrder),
    /// This sorting is similar to [`ByCommitTime`](Sorting::ByCommitTime), but adds a cutoff to not return commits older than
    /// a given time, stopping the iteration once no younger commits is queued to be traversed.
    ///
    /// As the query is usually repeated with different cutoff dates, this search mode benefits greatly from an object cache.
    ///
    /// In the *sample history* and a cut-off date of 4, the returned list of commits would be `8, 7, 6, 4`.
    ByCommitTimeCutoff {
        /// The order in which to prioritize lookups.
        order: CommitTimeOrder,
        /// The number of seconds since unix epoch, the same value obtained by any `gix_date::Time` structure and the way git counts time.
        seconds: gix_date::SecondsSinceUnixEpoch,
    },
}

/// The error is part of the item returned by the [Ancestors](super::Simple) iterator.
#[derive(Debug, thiserror::Error)]
#[allow(missing_docs)]
pub enum Error {
    #[error(transparent)]
    Find(#[from] gix_object::find::existing_iter::Error),
    #[error(transparent)]
    ObjectDecode(#[from] gix_object::decode::Error),
}

use Result as Either;

type QueueKey<T> = Either<T, Reverse<T>>;
type CommitDateQueue = gix_revwalk::PriorityQueue<QueueKey<SecondsSinceUnixEpoch>, (ObjectId, CommitState)>;
type Candidates = VecDeque<crate::commit::Info>;

fn to_queue_key(i: i64, order: CommitTimeOrder) -> QueueKey<i64> {
    match order {
        CommitTimeOrder::NewestFirst => Ok(i),
        CommitTimeOrder::OldestFirst => Err(Reverse(i)),
    }
}

/// The state used and potentially shared by multiple graph traversals.
#[derive(Clone)]
pub(super) struct State {
    next: VecDeque<(ObjectId, CommitState)>,
    queue: CommitDateQueue,
    buf: Vec<u8>,
    seen: gix_revwalk::graph::IdMap<CommitState>,
    parents_buf: Vec<u8>,
    parent_ids: SmallVec<[(ObjectId, SecondsSinceUnixEpoch); 2]>,
}

#[derive(Default)]
pub(super) struct Hide {
    tips: Vec<ObjectId>,
    state: Option<HiddenState>,
}

struct HiddenState {
    visible: State,
    candidates: Candidates,
    queue: gix_revwalk::PriorityQueue<HiddenQueueKey, ObjectId>,
    queued: gix_hashtable::HashSet<ObjectId>,
    commits: gix_revwalk::graph::IdMap<gix_revwalk::graph::Commit<()>>,
    buf: Vec<u8>,
    parent_ids: SmallVec<[(ObjectId, SecondsSinceUnixEpoch); 2]>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct HiddenQueueKey {
    generation: Option<gix_revwalk::graph::Generation>,
    time: SecondsSinceUnixEpoch,
}

#[derive(Debug, Clone, Copy)]
enum CommitState {
    /// The commit may be returned, it hasn't been hidden yet.
    Interesting,
    /// The commit should not be returned.
    Hidden,
}

impl CommitState {
    pub fn is_hidden(&self) -> bool {
        matches!(self, CommitState::Hidden)
    }
    pub fn is_interesting(&self) -> bool {
        matches!(self, CommitState::Interesting)
    }
}

impl Ord for HiddenQueueKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.generation
            .unwrap_or(gix_commitgraph::GENERATION_NUMBER_INFINITY)
            .cmp(&other.generation.unwrap_or(gix_commitgraph::GENERATION_NUMBER_INFINITY))
            .then(self.time.cmp(&other.time))
    }
}

impl PartialOrd for HiddenQueueKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

///
mod init {
    use std::cmp::Reverse;

    use super::{
        super::{simple::Sorting, Info, Parents, Simple},
        CommitDateQueue, CommitState, CommitTimeOrder, Error, Hide, State,
    };
    use gix_date::SecondsSinceUnixEpoch;
    use gix_hash::{oid, ObjectId};
    use gix_object::{CommitRefIter, FindExt};
    use Err as Oldest;
    use Ok as Newest;

    impl Default for State {
        fn default() -> Self {
            State {
                next: Default::default(),
                queue: gix_revwalk::PriorityQueue::new(),
                buf: vec![],
                seen: Default::default(),
                parents_buf: vec![],
                parent_ids: Default::default(),
            }
        }
    }

    impl State {
        fn clear(&mut self) {
            let Self {
                next,
                queue,
                buf,
                seen,
                parents_buf: _,
                parent_ids: _,
            } = self;
            next.clear();
            queue.clear();
            buf.clear();
            seen.clear();
        }
    }

    fn to_queue_key(i: i64, order: CommitTimeOrder) -> super::QueueKey<i64> {
        match order {
            CommitTimeOrder::NewestFirst => Newest(i),
            CommitTimeOrder::OldestFirst => Oldest(Reverse(i)),
        }
    }

    /// Builder
    impl<Find, Predicate> Simple<Find, Predicate>
    where
        Find: gix_object::Find,
    {
        /// Set the `sorting` method.
        pub fn sorting(mut self, sorting: Sorting) -> Result<Self, Error> {
            self.sorting = sorting;
            match self.sorting {
                Sorting::BreadthFirst => {
                    self.queue_to_vecdeque();
                }
                Sorting::ByCommitTime(order) | Sorting::ByCommitTimeCutoff { order, .. } => {
                    let state = &mut self.state;
                    for (commit_id, commit_state) in state.next.drain(..) {
                        add_to_queue(
                            commit_id,
                            commit_state,
                            order,
                            sorting.cutoff_time(),
                            &mut state.queue,
                            &self.objects,
                            &mut state.buf,
                        )?;
                    }
                }
            }
            Ok(self)
        }

        /// Change our commit parent handling mode to the given one.
        pub fn parents(mut self, mode: Parents) -> Self {
            self.parents = mode;
            if matches!(self.parents, Parents::First) {
                self.queue_to_vecdeque();
            }
            self
        }

        /// Hide the given `tips`, along with all commits reachable by them so that they will not be returned
        /// by the traversal.
        ///
        /// Hidden tips are traversed lazily on first iteration. Traversal still paints hidden history
        /// before visible commits are emitted, but it can stop early once all visible starting tips are hidden.
        ///
        /// Note that hidden objects are expected to exist.
        pub fn hide(mut self, tips: impl IntoIterator<Item = ObjectId>) -> Result<Self, Error> {
            let hidden_tips: Vec<_> = tips.into_iter().collect();
            if !hidden_tips.is_empty() {
                let hide = self.hide.get_or_insert_with(Hide::default);
                hide.tips.extend(hidden_tips);
                hide.state = None;
            }
            Ok(self)
        }

        /// Set the commitgraph as `cache` to greatly accelerate any traversal.
        ///
        /// The cache will be used if possible, but we will fall back without error to using the object
        /// database for commit lookup. If the cache is corrupt, we will fall back to the object database as well.
        pub fn commit_graph(mut self, cache: Option<gix_commitgraph::Graph>) -> Self {
            self.cache = cache;
            self
        }

        fn queue_to_vecdeque(&mut self) {
            let state = &mut self.state;
            state.next.extend(
                std::mem::replace(&mut state.queue, gix_revwalk::PriorityQueue::new())
                    .into_iter_unordered()
                    .map(|(_time, id)| id),
            );
        }
    }

    fn add_to_queue(
        commit_id: ObjectId,
        commit_state: CommitState,
        order: CommitTimeOrder,
        cutoff_time: Option<SecondsSinceUnixEpoch>,
        queue: &mut CommitDateQueue,
        objects: &impl gix_object::Find,
        buf: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let commit_iter = objects.find_commit_iter(&commit_id, buf)?;
        let time = commit_iter.committer()?.seconds();
        let key = to_queue_key(time, order);
        match (cutoff_time, order) {
            (Some(cutoff_time), _) if time >= cutoff_time => {
                queue.insert(key, (commit_id, commit_state));
            }
            (Some(_), _) => {}
            (None, _) => {
                queue.insert(key, (commit_id, commit_state));
            }
        }
        Ok(())
    }

    /// Lifecycle
    impl<Find> Simple<Find, fn(&oid) -> bool>
    where
        Find: gix_object::Find,
    {
        /// Create a new instance.
        ///
        /// * `find` - a way to lookup new object data during traversal by their `ObjectId`, writing their data into buffer and returning
        ///   an iterator over commit tokens if the object is present and is a commit. Caching should be implemented within this function
        ///   as needed.
        /// * `tips`
        ///   * the starting points of the iteration, usually commits
        ///   * each commit they lead to will only be returned once, including the tip that started it
        pub fn new(tips: impl IntoIterator<Item = impl Into<ObjectId>>, find: Find) -> Self {
            Self::filtered(tips, find, |_| true)
        }
    }

    /// Lifecycle
    impl<Find, Predicate> Simple<Find, Predicate>
    where
        Find: gix_object::Find,
        Predicate: FnMut(&oid) -> bool,
    {
        /// Create a new instance with commit filtering enabled.
        ///
        /// * `find` - a way to lookup new object data during traversal by their `ObjectId`, writing their data into buffer and returning
        ///   an iterator over commit tokens if the object is present and is a commit. Caching should be implemented within this function
        ///   as needed.
        /// * `tips`
        ///   * the starting points of the iteration, usually commits
        ///   * each commit they lead to will only be returned once, including the tip that started it
        /// * `predicate` - indicate whether a given commit should be included in the result as well
        ///   as whether its parent commits should be traversed.
        pub fn filtered(
            tips: impl IntoIterator<Item = impl Into<ObjectId>>,
            find: Find,
            mut predicate: Predicate,
        ) -> Self {
            let tips = tips.into_iter();
            let mut state = State::default();
            {
                state.clear();
                state.next.reserve(tips.size_hint().0);
                for tip in tips.map(Into::into) {
                    let commit_state = CommitState::Interesting;
                    let seen = state.seen.insert(tip, commit_state);
                    // We know there can only be duplicate interesting ones.
                    if seen.is_none() && predicate(&tip) {
                        state.next.push_back((tip, commit_state));
                    }
                }
            }
            Self {
                objects: find,
                cache: None,
                predicate,
                state,
                hide: None,
                parents: Default::default(),
                sorting: Default::default(),
            }
        }
    }

    /// Access
    impl<Find, Predicate> Simple<Find, Predicate> {
        /// Return an iterator for accessing data of the current commit, parsed lazily.
        pub fn commit_iter(&self) -> CommitRefIter<'_> {
            CommitRefIter::from_bytes(self.commit_data())
        }

        /// Return the current commits' raw data, which can be parsed using [`gix_object::CommitRef::from_bytes()`].
        pub fn commit_data(&self) -> &[u8] {
            self.hide
                .as_ref()
                .and_then(|hide| hide.state.as_ref())
                .map_or(&self.state.buf, |hidden| &hidden.visible.buf)
        }
    }

    impl<Find, Predicate> Iterator for Simple<Find, Predicate>
    where
        Find: gix_object::Find,
        Predicate: FnMut(&oid) -> bool,
    {
        type Item = Result<Info, Error>;

        fn next(&mut self) -> Option<Self::Item> {
            if self.hide.is_some() {
                self.next_with_hide()
            } else if matches!(self.parents, Parents::First) {
                super::next_by_topology(
                    &self.objects,
                    &mut self.cache,
                    &mut self.predicate,
                    &mut self.state,
                    self.parents,
                )
            } else {
                super::next_by_commit_date(
                    &self.objects,
                    &mut self.cache,
                    &mut self.predicate,
                    &mut self.state,
                    self.sorting,
                )
            }
        }
    }

    impl Sorting {
        /// If not topo sort, provide the cutoff date if present.
        fn cutoff_time(&self) -> Option<SecondsSinceUnixEpoch> {
            match self {
                Sorting::ByCommitTimeCutoff { seconds, .. } => Some(*seconds),
                _ => None,
            }
        }
    }

    /// Utilities
    impl<Find, Predicate> Simple<Find, Predicate>
    where
        Find: gix_object::Find,
        Predicate: FnMut(&oid) -> bool,
    {
        fn next_with_hide(&mut self) -> Option<Result<Info, Error>> {
            let Self {
                objects,
                cache,
                predicate,
                state,
                hide,
                parents,
                sorting,
            } = self;

            let hide = hide.as_mut().expect("checked above");
            if hide.state.is_none() {
                match super::init_hidden_state(objects, cache, std::mem::take(state), &hide.tips) {
                    Ok(hidden) => hide.state = Some(hidden),
                    Err(err) => return Some(Err(err)),
                }
            }
            let hidden = hide.state.as_mut().expect("initialized above");

            loop {
                while hidden
                    .candidates
                    .front()
                    .is_some_and(|info| hidden.visible.seen.get(&info.id).is_some_and(CommitState::is_hidden))
                {
                    hidden.candidates.pop_front();
                }

                if let Some(front) = hidden.candidates.front() {
                    match super::candidate_is_ready(front.id, cache.as_ref(), hidden) {
                        Ok(true) => return hidden.candidates.pop_front().map(Ok),
                        Ok(false) => match super::advance_hidden(objects, cache, hidden) {
                            Ok(true) => continue,
                            Ok(false) => return hidden.candidates.pop_front().map(Ok),
                            Err(err) => return Some(Err(err)),
                        },
                        Err(err) => return Some(Err(err)),
                    }
                }

                match super::advance_visible_until_candidate(
                    objects,
                    cache,
                    predicate,
                    &mut hidden.visible,
                    &mut hidden.candidates,
                    *parents,
                    *sorting,
                ) {
                    Ok(true) => {}
                    Ok(false) => return None,
                    Err(err) => return Some(Err(err)),
                }
            }
        }
    }
}

fn next_by_commit_date<Find, Predicate>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    predicate: &mut Predicate,
    state: &mut State,
    sorting: Sorting,
) -> Option<Result<Info, Error>>
where
    Find: gix_object::Find,
    Predicate: FnMut(&gix_hash::oid) -> bool,
{
    let (order, cutoff) = match sorting {
        Sorting::BreadthFirst => return next_by_topology(objects, cache, predicate, state, Parents::All),
        Sorting::ByCommitTime(order) => (order, None),
        Sorting::ByCommitTimeCutoff { order, seconds } => (order, Some(seconds)),
    };
    let next = &mut state.queue;

    loop {
        let (commit_time, (oid, _queued_commit_state)) = match next.pop()? {
            (Ok(t) | Err(Reverse(t)), o) => (t, o),
        };
        let mut parents: ParentIds = Default::default();
        let commit_state = *state.seen.get(&oid).expect("every commit we traverse has state added");
        match super::find(cache.as_ref(), objects, &oid, &mut state.buf) {
            Ok(super::Either::CachedCommit(commit)) => {
                if !collect_parents(&mut state.parent_ids, cache.as_ref(), commit.iter_parents()) {
                    *cache = None;
                    return next_by_commit_date(objects, cache, predicate, state, sorting);
                }
                for (id, parent_commit_time) in state.parent_ids.drain(..) {
                    parents.push(id);
                    insert_visible_parent_into_queue(&mut state.seen, id, predicate, next, order, cutoff, || {
                        parent_commit_time
                    });
                }
            }
            Ok(super::Either::CommitRefIter(commit_iter)) => {
                for token in commit_iter {
                    match token {
                        Ok(gix_object::commit::ref_iter::Token::Tree { .. }) => continue,
                        Ok(gix_object::commit::ref_iter::Token::Parent { id }) => {
                            parents.push(id);
                            insert_visible_parent_into_queue(
                                &mut state.seen,
                                id,
                                predicate,
                                next,
                                order,
                                cutoff,
                                || {
                                    let parent = objects.find_commit_iter(id.as_ref(), &mut state.parents_buf).ok();
                                    parent
                                        .and_then(|parent| parent.committer().ok().map(|committer| committer.seconds()))
                                        .unwrap_or_default()
                                },
                            );
                        }
                        Ok(_unused_token) => break,
                        Err(err) => return Some(Err(err.into())),
                    }
                }
            }
            Err(err) => return Some(Err(err.into())),
        }
        if commit_state.is_interesting() {
            return Some(Ok(Info {
                id: oid,
                parent_ids: parents,
                commit_time: Some(commit_time),
            }));
        }
    }
}

fn next_by_topology<Find, Predicate>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    predicate: &mut Predicate,
    state: &mut State,
    parents_mode: Parents,
) -> Option<Result<Info, Error>>
where
    Find: gix_object::Find,
    Predicate: FnMut(&gix_hash::oid) -> bool,
{
    let next = &mut state.next;
    loop {
        let (oid, _queued_commit_state) = next.pop_front()?;
        let mut parents: ParentIds = Default::default();
        let commit_state = *state.seen.get(&oid).expect("every commit we traverse has state added");
        match super::find(cache.as_ref(), objects, &oid, &mut state.buf) {
            Ok(super::Either::CachedCommit(commit)) => {
                if !collect_parents(&mut state.parent_ids, cache.as_ref(), commit.iter_parents()) {
                    *cache = None;
                    return next_by_topology(objects, cache, predicate, state, parents_mode);
                }

                for (pid, _commit_time) in state.parent_ids.drain(..) {
                    parents.push(pid);
                    insert_visible_parent_into_next(&mut state.seen, pid, predicate, next);
                    if commit_state.is_interesting() && matches!(parents_mode, Parents::First) {
                        break;
                    }
                }
            }
            Ok(super::Either::CommitRefIter(commit_iter)) => {
                for token in commit_iter {
                    match token {
                        Ok(gix_object::commit::ref_iter::Token::Tree { .. }) => continue,
                        Ok(gix_object::commit::ref_iter::Token::Parent { id: pid }) => {
                            parents.push(pid);
                            insert_visible_parent_into_next(&mut state.seen, pid, predicate, next);
                            if commit_state.is_interesting() && matches!(parents_mode, Parents::First) {
                                break;
                            }
                        }
                        Ok(_a_token_past_the_parents) => break,
                        Err(err) => return Some(Err(err.into())),
                    }
                }
            }
            Err(err) => return Some(Err(err.into())),
        }
        if commit_state.is_interesting() {
            return Some(Ok(Info {
                id: oid,
                parent_ids: parents,
                commit_time: None,
            }));
        }
    }
}

fn advance_visible_until_candidate<Find, Predicate>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    predicate: &mut Predicate,
    state: &mut State,
    candidates: &mut Candidates,
    parents_mode: Parents,
    sorting: Sorting,
) -> Result<bool, Error>
where
    Find: gix_object::Find,
    Predicate: FnMut(&gix_hash::oid) -> bool,
{
    while candidates.is_empty() {
        let next = if matches!(parents_mode, Parents::First) || matches!(sorting, Sorting::BreadthFirst) {
            advance_visible_topology(objects, cache, predicate, state, candidates, parents_mode)?
        } else {
            advance_visible_commit_date(objects, cache, predicate, state, candidates, sorting)?
        };
        if !next {
            return Ok(false);
        }
    }
    Ok(true)
}

fn advance_visible_commit_date<Find, Predicate>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    predicate: &mut Predicate,
    state: &mut State,
    candidates: &mut Candidates,
    sorting: Sorting,
) -> Result<bool, Error>
where
    Find: gix_object::Find,
    Predicate: FnMut(&gix_hash::oid) -> bool,
{
    let (order, cutoff) = match sorting {
        Sorting::ByCommitTime(order) => (order, None),
        Sorting::ByCommitTimeCutoff { order, seconds } => (order, Some(seconds)),
        Sorting::BreadthFirst => unreachable!("handled by caller"),
    };

    let Some((commit_time, (oid, _queued_commit_state))) = state.queue.pop().map(|(key, value)| match key {
        Ok(t) | Err(Reverse(t)) => (t, value),
    }) else {
        return Ok(false);
    };
    let mut parents: ParentIds = Default::default();
    let commit_state = *state.seen.get(&oid).expect("every commit we traverse has state added");
    match super::find(cache.as_ref(), objects, &oid, &mut state.buf)? {
        super::Either::CachedCommit(commit) => {
            if !collect_parents(&mut state.parent_ids, cache.as_ref(), commit.iter_parents()) {
                *cache = None;
                return advance_visible_commit_date(objects, cache, predicate, state, candidates, sorting);
            }
            for (id, parent_commit_time) in state.parent_ids.drain(..) {
                parents.push(id);
                insert_visible_parent_into_queue(
                    &mut state.seen,
                    id,
                    predicate,
                    &mut state.queue,
                    order,
                    cutoff,
                    || parent_commit_time,
                );
            }
        }
        super::Either::CommitRefIter(commit_iter) => {
            for token in commit_iter {
                match token {
                    Ok(gix_object::commit::ref_iter::Token::Tree { .. }) => continue,
                    Ok(gix_object::commit::ref_iter::Token::Parent { id }) => {
                        parents.push(id);
                        insert_visible_parent_into_queue(
                            &mut state.seen,
                            id,
                            predicate,
                            &mut state.queue,
                            order,
                            cutoff,
                            || {
                                let parent = objects.find_commit_iter(id.as_ref(), &mut state.parents_buf).ok();
                                parent
                                    .and_then(|parent| parent.committer().ok().map(|committer| committer.seconds()))
                                    .unwrap_or_default()
                            },
                        );
                    }
                    Ok(_unused_token) => break,
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }
    if commit_state.is_interesting() {
        candidates.push_back(Info {
            id: oid,
            parent_ids: parents,
            commit_time: Some(commit_time),
        });
    }
    Ok(true)
}

fn advance_visible_topology<Find, Predicate>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    predicate: &mut Predicate,
    state: &mut State,
    candidates: &mut Candidates,
    parents_mode: Parents,
) -> Result<bool, Error>
where
    Find: gix_object::Find,
    Predicate: FnMut(&gix_hash::oid) -> bool,
{
    let Some((oid, _queued_commit_state)) = state.next.pop_front() else {
        return Ok(false);
    };
    let mut parents: ParentIds = Default::default();
    let commit_state = *state.seen.get(&oid).expect("every commit we traverse has state added");
    match super::find(cache.as_ref(), objects, &oid, &mut state.buf)? {
        super::Either::CachedCommit(commit) => {
            if !collect_parents(&mut state.parent_ids, cache.as_ref(), commit.iter_parents()) {
                *cache = None;
                return advance_visible_topology(objects, cache, predicate, state, candidates, parents_mode);
            }
            for (pid, _commit_time) in state.parent_ids.drain(..) {
                parents.push(pid);
                insert_visible_parent_into_next(&mut state.seen, pid, predicate, &mut state.next);
                if commit_state.is_interesting() && matches!(parents_mode, Parents::First) {
                    break;
                }
            }
        }
        super::Either::CommitRefIter(commit_iter) => {
            for token in commit_iter {
                match token {
                    Ok(gix_object::commit::ref_iter::Token::Tree { .. }) => continue,
                    Ok(gix_object::commit::ref_iter::Token::Parent { id: pid }) => {
                        parents.push(pid);
                        insert_visible_parent_into_next(&mut state.seen, pid, predicate, &mut state.next);
                        if commit_state.is_interesting() && matches!(parents_mode, Parents::First) {
                            break;
                        }
                    }
                    Ok(_a_token_past_the_parents) => break,
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }
    if commit_state.is_interesting() {
        candidates.push_back(Info {
            id: oid,
            parent_ids: parents,
            commit_time: None,
        });
    }
    Ok(true)
}

fn insert_visible_parent_into_next(
    seen: &mut gix_revwalk::graph::IdMap<CommitState>,
    parent_id: ObjectId,
    predicate: &mut impl FnMut(&gix_hash::oid) -> bool,
    next: &mut VecDeque<(ObjectId, CommitState)>,
) {
    let enqueue = match seen.entry(parent_id) {
        gix_hashtable::hash_map::Entry::Occupied(_) => false,
        gix_hashtable::hash_map::Entry::Vacant(entry) => {
            entry.insert(CommitState::Interesting);
            predicate(&parent_id)
        }
    };
    if enqueue {
        next.push_back((parent_id, CommitState::Interesting));
    }
}

#[allow(clippy::too_many_arguments)]
fn insert_visible_parent_into_queue(
    seen: &mut gix_revwalk::graph::IdMap<CommitState>,
    parent_id: ObjectId,
    predicate: &mut impl FnMut(&gix_hash::oid) -> bool,
    queue: &mut CommitDateQueue,
    order: CommitTimeOrder,
    cutoff: Option<SecondsSinceUnixEpoch>,
    get_parent_commit_time: impl FnOnce() -> SecondsSinceUnixEpoch,
) {
    let enqueue = match seen.entry(parent_id) {
        gix_hashtable::hash_map::Entry::Occupied(_) => false,
        gix_hashtable::hash_map::Entry::Vacant(entry) => {
            entry.insert(CommitState::Interesting);
            predicate(&parent_id)
        }
    };

    if enqueue {
        let parent_commit_time = get_parent_commit_time();
        let key = to_queue_key(parent_commit_time, order);
        match cutoff {
            Some(cutoff_older_than) if parent_commit_time < cutoff_older_than => {}
            Some(_) | None => queue.insert(key, (parent_id, CommitState::Interesting)),
        }
    }
}

fn init_hidden_state<Find>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    visible: State,
    tips: &[ObjectId],
) -> Result<HiddenState, Error>
where
    Find: gix_object::Find,
{
    let mut hidden = HiddenState {
        visible,
        candidates: Candidates::default(),
        queue: gix_revwalk::PriorityQueue::new(),
        queued: gix_hashtable::HashSet::default(),
        commits: Default::default(),
        buf: Vec::new(),
        parent_ids: Default::default(),
    };
    for tip in tips {
        mark_visible_commit_hidden(&mut hidden.visible.seen, &mut hidden.candidates, *tip);
        enqueue_hidden(objects, cache, &mut hidden, *tip)?;
    }
    Ok(hidden)
}

fn candidate_is_ready(
    candidate: ObjectId,
    cache: Option<&gix_commitgraph::Graph>,
    hidden: &HiddenState,
) -> Result<bool, Error> {
    if hidden.visible.seen.get(&candidate).is_some_and(CommitState::is_hidden) {
        return Ok(true);
    }
    let Some((hidden_key, _)) = hidden.queue.peek() else {
        return Ok(true);
    };
    let Some(candidate_generation) = candidate_generation(cache, candidate) else {
        return Ok(false);
    };
    Ok(hidden_key
        .generation
        .is_some_and(|hidden_generation| hidden_generation < candidate_generation))
}

fn candidate_generation(
    cache: Option<&gix_commitgraph::Graph>,
    id: ObjectId,
) -> Option<gix_revwalk::graph::Generation> {
    cache.and_then(|cache| cache.commit_by_id(id.as_ref()).map(|commit| commit.generation()))
}

fn advance_hidden<Find>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    hidden: &mut HiddenState,
) -> Result<bool, Error>
where
    Find: gix_object::Find,
{
    let Some((_key, id)) = hidden.queue.pop() else {
        return Ok(false);
    };
    let parents = hidden
        .commits
        .get(&id)
        .expect("queued commits are loaded")
        .parents
        .clone();
    for parent_id in parents {
        if mark_visible_commit_hidden(&mut hidden.visible.seen, &mut hidden.candidates, parent_id) {
            enqueue_hidden(objects, cache, hidden, parent_id)?;
        }
    }
    Ok(true)
}

fn enqueue_hidden<Find>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    hidden: &mut HiddenState,
    id: ObjectId,
) -> Result<(), Error>
where
    Find: gix_object::Find,
{
    if !hidden.queued.insert(id) {
        return Ok(());
    }
    load_hidden_commit(
        objects,
        cache,
        &mut hidden.commits,
        id,
        &mut hidden.buf,
        &mut hidden.parent_ids,
    )?;
    let commit = hidden.commits.get(&id).expect("loaded above");
    hidden.queue.insert(
        HiddenQueueKey {
            generation: commit.generation,
            time: commit.commit_time,
        },
        id,
    );
    Ok(())
}

fn load_hidden_commit<Find>(
    objects: &Find,
    cache: &mut Option<gix_commitgraph::Graph>,
    commits: &mut gix_revwalk::graph::IdMap<gix_revwalk::graph::Commit<()>>,
    id: ObjectId,
    buf: &mut Vec<u8>,
    parent_ids: &mut SmallVec<[(ObjectId, SecondsSinceUnixEpoch); 2]>,
) -> Result<(), Error>
where
    Find: gix_object::Find,
{
    if commits.contains_key(&id) {
        return Ok(());
    }
    loop {
        match super::find(cache.as_ref(), objects, &id, buf)? {
            super::Either::CachedCommit(commit) => {
                if !collect_parents(parent_ids, cache.as_ref(), commit.iter_parents()) {
                    *cache = None;
                    continue;
                }
                commits.insert(
                    id,
                    gix_revwalk::graph::Commit {
                        parents: parent_ids.drain(..).map(|(parent_id, _)| parent_id).collect(),
                        commit_time: commit.committer_timestamp() as SecondsSinceUnixEpoch,
                        generation: Some(commit.generation()),
                        data: (),
                    },
                );
                return Ok(());
            }
            super::Either::CommitRefIter(commit_iter) => {
                use gix_object::commit::ref_iter::Token;
                let mut parents = SmallVec::default();
                let mut commit_time = None;
                for token in commit_iter {
                    match token? {
                        Token::Tree { .. } => {}
                        Token::Parent { id } => parents.push(id),
                        Token::Author { .. } => {}
                        Token::Committer { signature } => {
                            commit_time = Some(signature.seconds());
                            break;
                        }
                        _ => break,
                    }
                }
                commits.insert(
                    id,
                    gix_revwalk::graph::Commit {
                        parents,
                        commit_time: commit_time.unwrap_or_default(),
                        generation: None,
                        data: (),
                    },
                );
                return Ok(());
            }
        }
    }
}

#[inline]
fn remove_candidate(candidates: &mut Candidates, remove: ObjectId) -> Option<()> {
    let pos = candidates
        .iter_mut()
        .enumerate()
        .find_map(|(idx, info)| (info.id == remove).then_some(idx))?;
    candidates.remove(pos);
    None
}

fn mark_visible_commit_hidden(
    seen: &mut gix_revwalk::graph::IdMap<CommitState>,
    candidates: &mut Candidates,
    id: ObjectId,
) -> bool {
    match seen.entry(id) {
        gix_hashtable::hash_map::Entry::Occupied(mut entry) => match *entry.get() {
            CommitState::Hidden => false,
            CommitState::Interesting => {
                entry.insert(CommitState::Hidden);
                remove_candidate(candidates, id);
                true
            }
        },
        gix_hashtable::hash_map::Entry::Vacant(entry) => {
            entry.insert(CommitState::Hidden);
            true
        }
    }
}

fn collect_parents(
    dest: &mut SmallVec<[(gix_hash::ObjectId, gix_date::SecondsSinceUnixEpoch); 2]>,
    cache: Option<&gix_commitgraph::Graph>,
    parents: gix_commitgraph::file::commit::Parents<'_>,
) -> bool {
    dest.clear();
    let cache = cache.as_ref().expect("parents iter is available, backed by `cache`");
    for parent_id in parents {
        match parent_id {
            Ok(pos) => dest.push({
                let parent = cache.commit_at(pos);
                (
                    parent.id().to_owned(),
                    parent.committer_timestamp() as gix_date::SecondsSinceUnixEpoch, // we can't handle errors here and trying seems overkill
                )
            }),
            Err(_err) => return false,
        }
    }
    true
}

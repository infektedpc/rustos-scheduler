//! A single schedulable task: its identity, state, priority, stack,
//! entry point, and saved [`Context`](crate::context::Context).
//!
//! A task is created with [`Task::prepare_stack`] (lays out its stack
//! in kernel memory) followed by [`Task::new`] (records the prepared
//! stack pointer in its context). The scheduler owns tasks after that;
//! the kernel owns the backing stack memory and must keep it alive
//! until the task is `Terminated` and reaped.

use crate::context::Context;
use crate::timer::{ticks_per_timeslice, TICK_HZ};

/// Opaque task identifier. Assigned by the [`Scheduler`](crate::Scheduler),
/// starting at 1 (0 is reserved for "no task").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TaskId(pub u64);

impl TaskId {
    pub const NONE: TaskId = TaskId(0);
}

/// Lifecycle state of a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    /// Eligible to run; waiting for the scheduler to pick it.
    Ready,
    /// Currently executing on a CPU.
    Running,
    /// Waiting on something (I/O, another task, a timer). `blocked_on`
    /// says what — see [`Task::blocked_on`].
    Blocked,
    /// Finished (or killed). Never scheduled again.
    Terminated,
}

/// Entry point of a task: a plain function that never returns
/// (it loops, halts, or calls the exit syscall). Declared `fn()`,
/// not `fn() -> !`: a diverging fn item does not coerce to `fn()`
/// in this toolchain, so entries are `fn()` whose bodies diverge
/// (an infinite loop) instead.
pub type TaskEntry = fn();

/// First fd `open` hands out: 0/1/2 stay stdio (Batch 14).
pub const FIRST_FD: u64 = 3;
/// Open files per task (Batch 14): fds `FIRST_FD..FIRST_FD +
/// MAX_OPEN_FILES`. A task that fills its table gets `-EMFILE`.
pub const MAX_OPEN_FILES: usize = 16;

/// One open file in a task's fd table (Batch 14).
///
/// The scheduler stores the entry opaquely — the `inode` is a
/// filesystem inode number owned by the kernel's fs module, and
/// the scheduler never interprets it. A file streams bytes from
/// `offset`; a directory yields one entry name per `read`, tracked
/// by `next_entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenFile {
    /// A regular file: `inode` in the root fs, `offset` bytes in.
    File { inode: u32, offset: u64 },
    /// A directory: `inode` in the root fs, `next_entry` entries
    /// already yielded by `read`.
    Dir { inode: u32, next_entry: usize },
}

/// Placeholder entry for ring-3 tasks (see [`Task::new_for_user`]):
/// the first switch to such a task `ret`s into the iretq stub, not
/// into this function, so it must never run. If it ever did, the
/// safe behaviour is to spin forever — returning would `ret` into
/// whatever sits above the (empty) stack.
fn user_entry_placeholder() {
    loop {
        core::hint::spin_loop();
    }
}

/// A task.
#[derive(Debug)]
pub struct Task {
    pub id: TaskId,
    /// Human-readable name, for logs and the shell's `ps`-style output.
    pub name: &'static str,
    pub state: TaskState,
    /// Priority, 0..=255. **Higher runs first.** Ties are broken
    /// round-robin. There is no aging yet, so a steady stream of
    /// high-priority Ready tasks can starve lower ones — documented
    /// in the README as a known limitation.
    pub priority: u8,
    /// Entry point (also stored in `context.rip`).
    pub entry: TaskEntry,
    /// Saved CPU context (registers + stack pointer).
    pub context: Context,
    /// One-past-the-end address of the task's stack.
    pub stack_top: u64,
    /// Size of the task's stack, in bytes.
    pub stack_size: usize,
    /// Ticks of CPU this task has consumed in total.
    pub ticks_run: u64,
    /// Ticks left in the current timeslice. Reset to a full slice
    /// whenever the task is (re)scheduled.
    pub quantum_left: u32,
    /// What a Blocked task is waiting on, if anything. Convention:
    /// 0 = I/O, 1 = timer/sleep, 2 = another task (join). The kernel
    /// and drivers define the codes; the scheduler only stores them.
    pub blocked_on: Option<u32>,
    /// Exit code, once Terminated.
    pub exit_code: Option<i32>,
    /// Open files (Batch 14): fds `FIRST_FD..FIRST_FD +
    /// MAX_OPEN_FILES`, one slot per fd — `None` is a free slot.
    /// Fds 0/1/2 are stdio and never live here. The table dies
    /// with the task: a terminated task's entries are never
    /// reachable again, and no other task can see them.
    pub fds: [Option<OpenFile>; MAX_OPEN_FILES],
    /// True for a ring-3 (userspace) task: its entry point is a raw
    /// program address (not a Rust fn), its `stack_top` is the top
    /// of its *kernel* stack (what `TSS.rsp[0]` points at when it
    /// runs), and its faults and syscall buffers are handled as
    /// user faults / user buffers (see `rustos-kernel`). False for
    /// kernel tasks.
    pub is_user: bool,
}

impl Task {
    /// Lay out a task stack in kernel memory and return the initial
    /// `rsp` to pass to [`Task::new`].
    ///
    /// # Safety
    ///
    /// `stack` must point at `stack_size` writable bytes that belong
    /// to this task alone and stay alive until the task terminates.
    pub unsafe fn prepare_stack(
        stack: *mut u8,
        stack_size: usize,
        entry: TaskEntry,
    ) -> Option<u64> {
        unsafe { crate::context::prepare_initial_stack_raw(stack, stack_size, entry as u64) }
    }

    /// Create a task. `initial_rsp` must be the value returned by
    /// [`Task::prepare_stack`] for this task's stack; `stack_top` is
    /// the one-past-the-end address of that stack.
    pub fn new(
        id: TaskId,
        name: &'static str,
        priority: u8,
        initial_rsp: u64,
        stack_top: u64,
        stack_size: usize,
        entry: TaskEntry,
    ) -> Self {
        Task {
            id,
            name,
            state: TaskState::Ready,
            priority,
            entry,
            context: Context::new(entry as u64, initial_rsp),
            stack_top,
            stack_size,
            ticks_run: 0,
            quantum_left: ticks_per_timeslice(TICK_HZ),
            blocked_on: None,
            exit_code: None,
            fds: [None; MAX_OPEN_FILES],
            is_user: false,
        }
    }

    /// Create a ring-3 (userspace) task whose entry point is a raw
    /// address — a program's ELF entry — not a Rust function.
    /// `initial_rsp` must be the value returned by
    /// [`crate::context::prepare_ring3_stack`] for this task's
    /// *kernel* stack; `stack_top` is that kernel stack's
    /// one-past-the-end address (also what `TSS.rsp[0]` is set to
    /// when this task runs, so privilege transitions land on it).
    ///
    /// The `entry` field holds a placeholder that is never called:
    /// the first switch to this task `ret`s into the iretq stub
    /// (see [`crate::context::prepare_ring3_stack`]), not into
    /// `entry` — the real entry lives in `context.rip` (and in the
    /// iretq frame on the initial stack).
    pub fn new_for_user(
        id: TaskId,
        name: &'static str,
        priority: u8,
        initial_rsp: u64,
        stack_top: u64,
        stack_size: usize,
        entry_rip: u64,
    ) -> Self {
        Task {
            id,
            name,
            state: TaskState::Ready,
            priority,
            entry: user_entry_placeholder,
            context: Context::new(entry_rip, initial_rsp),
            stack_top,
            stack_size,
            ticks_run: 0,
            quantum_left: ticks_per_timeslice(TICK_HZ),
            blocked_on: None,
            exit_code: None,
            fds: [None; MAX_OPEN_FILES],
            is_user: true,
        }
    }

    /// Start of the stack (lowest address).
    pub fn stack_bottom(&self) -> u64 {
        self.stack_top.saturating_sub(self.stack_size as u64)
    }

    /// True if `addr` lies inside this task's stack.
    pub fn stack_contains(&self, addr: u64) -> bool {
        addr >= self.stack_bottom() && addr < self.stack_top
    }

    /// True if the task can be scheduled right now.
    pub fn is_ready(&self) -> bool {
        self.state == TaskState::Ready
    }

    /// Open-file table (Batch 14): slot index for `fd`, or `None`
    /// for stdio (0/1/2) and out-of-range fds.
    fn fd_slot(fd: u64) -> Option<usize> {
        let slot = fd.checked_sub(FIRST_FD)? as usize;
        if slot < MAX_OPEN_FILES {
            Some(slot)
        } else {
            None
        }
    }

    /// Allocate the lowest free fd for `entry`: `Some(fd)` with
    /// `fd >= FIRST_FD`, or `None` when the table is full.
    pub fn alloc_fd(&mut self, entry: OpenFile) -> Option<u64> {
        for (i, slot) in self.fds.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(entry);
                return Some(FIRST_FD + i as u64);
            }
        }
        None
    }

    /// The open-file entry for `fd`, or `None` for stdio,
    /// out-of-range, or unopened fds.
    pub fn fd_entry(&self, fd: u64) -> Option<OpenFile> {
        Self::fd_slot(fd).and_then(|i| self.fds[i])
    }

    /// Replace the entry for an open `fd` (advancing a file offset
    /// or a directory cursor). False for stdio, out-of-range, or
    /// unopened fds — the entry is left untouched.
    pub fn set_fd(&mut self, fd: u64, entry: OpenFile) -> bool {
        match Self::fd_slot(fd) {
            Some(i) if self.fds[i].is_some() => {
                self.fds[i] = Some(entry);
                true
            }
            _ => false,
        }
    }

    /// Close `fd`, freeing its slot. False for stdio,
    /// out-of-range, or unopened fds.
    pub fn close_fd(&mut self, fd: u64) -> bool {
        match Self::fd_slot(fd) {
            Some(i) if self.fds[i].is_some() => {
                self.fds[i] = None;
                true
            }
            _ => false,
        }
    }

    /// Reset the timeslice quantum (called when the task is scheduled).
    pub fn reset_quantum(&mut self) {
        self.quantum_left = ticks_per_timeslice(TICK_HZ);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_entry() {}

    /// A stack buffer owned by the test; returns (rsp, top, size).
    fn make_stack(entry: TaskEntry) -> (Vec<u8>, u64, u64, usize) {
        let mut buf = vec![0u8; 8192];
        let rsp = unsafe { Task::prepare_stack(buf.as_mut_ptr(), buf.len(), entry) }
            .expect("stack big enough");
        let top = buf.as_ptr() as u64 + buf.len() as u64;
        (buf, rsp, top, 8192)
    }

    #[test]
    fn new_task_initial_state_and_context() {
        let (_buf, rsp, top, size) = make_stack(dummy_entry);
        let task = Task::new(TaskId(1), "shell", 5, rsp, top, size, dummy_entry);
        assert_eq!(task.id, TaskId(1));
        assert_eq!(task.name, "shell");
        assert_eq!(task.state, TaskState::Ready);
        assert_eq!(task.priority, 5);
        assert_eq!(task.context.rip, dummy_entry as *const () as u64);
        assert_eq!(task.context.rsp, rsp);
        assert_eq!(task.context.rflags, 0x202);
        assert_eq!(task.ticks_run, 0);
        assert!(task.quantum_left > 0);
        assert_eq!(task.blocked_on, None);
        assert_eq!(task.exit_code, None);
        assert!(task.is_ready());
    }

    #[test]
    fn stack_bounds() {
        let (_buf, rsp, top, size) = make_stack(dummy_entry);
        let task = Task::new(TaskId(1), "t", 0, rsp, top, size, dummy_entry);
        assert_eq!(task.stack_bottom(), top - 8192);
        assert!(task.stack_contains(top - 1));
        assert!(task.stack_contains(task.stack_bottom()));
        assert!(!task.stack_contains(top));
        assert!(!task.stack_contains(0));
    }

    #[test]
    fn fd_table_allocs_from_three_and_frees_slots() {
        // Batch 14: fds start at 3, the lowest free slot is reused,
        // stdio and out-of-range fds are never table entries, and
        // a full table refuses a 17th open.
        let (_buf, rsp, top, size) = make_stack(dummy_entry);
        let mut task = Task::new(TaskId(1), "t", 0, rsp, top, size, dummy_entry);
        assert_eq!(task.fd_entry(0), None);
        assert_eq!(task.fd_entry(2), None);
        assert_eq!(task.fd_entry(3), None);
        let file = OpenFile::File { inode: 1, offset: 0 };
        assert_eq!(task.alloc_fd(file), Some(3));
        assert_eq!(task.alloc_fd(file), Some(4));
        assert_eq!(task.fd_entry(3), Some(file));
        assert_eq!(task.fd_entry(4), Some(file));
        // Advancing the offset replaces the entry in place.
        assert!(task.set_fd(3, OpenFile::File { inode: 1, offset: 9 }));
        assert_eq!(
            task.fd_entry(3),
            Some(OpenFile::File { inode: 1, offset: 9 })
        );
        // Closing frees the lowest slot first.
        assert!(task.close_fd(3));
        assert_eq!(task.fd_entry(3), None);
        assert_eq!(task.alloc_fd(file), Some(3));
        // Double close, stdio close, and out-of-range close fail.
        assert!(task.close_fd(3));
        assert!(!task.close_fd(3));
        assert!(!task.close_fd(0));
        assert!(!task.close_fd(2));
        assert!(!task.close_fd(3 + MAX_OPEN_FILES as u64));
        assert!(!task.set_fd(3, file));
        // Fill the table: fd 4 is still open, so 15 slots are
        // free — the 16th fill is the last one, and the next open
        // after that fails.
        for _ in 0..MAX_OPEN_FILES - 1 {
            assert!(task.alloc_fd(file).is_some());
        }
        assert_eq!(task.alloc_fd(file), None);
        // A directory entry is a distinct shape in the same table.
        let mut task2 = Task::new(TaskId(2), "u", 0, rsp, top, size, dummy_entry);
        let dir = OpenFile::Dir { inode: 0, next_entry: 0 };
        assert_eq!(task2.alloc_fd(dir), Some(3));
        assert_eq!(task2.fd_entry(3), Some(dir));
        assert!(task2.set_fd(3, OpenFile::Dir { inode: 0, next_entry: 2 }));
        assert_eq!(
            task2.fd_entry(3),
            Some(OpenFile::Dir { inode: 0, next_entry: 2 })
        );
    }
}

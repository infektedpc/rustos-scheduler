//! `rustos-scheduler` — preemptive round-robin scheduler for RustOS.
//!
//! Modules:
//!
//! * [`context`] — the saved CPU state of a task (`Context`) and the
//!   `switch()` that swaps one task's registers/stack for another's
//!   (x86_64 and riscv64 — one file, one shape, different registers).
//!   This is the only hardware-specific part.
//! * [`task`] — a [`Task`]: id, state, priority, entry point, stack,
//!   saved context, accounting.
//! * [`scheduler`] — the [`Scheduler`]: priority-ordered round-robin
//!   queues (implemented as a scan over one task list), `tick()` for
//!   timer-driven preemption, `yield_now()`, `block()`/`unblock()`,
//!   `exit()`.
//! * [`timer`] — tick bookkeeping: how many PIT ticks make one
//!   timeslice, uptime, slice-boundary detection.
//! * [`syscall`] — dispatch of the scheduler-related syscalls from
//!   `rustos-shell` (`SYS_YIELD = 24`, `SYS_EXIT = 60`); the numbers
//!   match `rustos-shell/src/syscall.rs` exactly.
//!
//! The crate is `#![no_std]` outside tests (`core` + `alloc` only, no
//! external crates), so it can link into `rustos-kernel`. All scheduling
//! decisions are pure logic over the task list and are unit-tested on
//! the host; [`context::switch`] and [`context::enter`] are exercised
//! too, by a real round-trip between two prepared stacks on the host
//! (see the context module's tests) — that test exists because a
//! layout drift there wedged the first live boot of Batch 7, and a
//! pure-logic test could not have caught it.
//!
//! # Wiring into the kernel
//!
//! ```ignore
//! // rustos-kernel, after gdt::init() / interrupts::init_idt():
//! let mut sched = Scheduler::new();
//! // Stacks are kernel memory (e.g. pages from BootInfoFrameAllocator,
//! // or 'static arrays); prepare each one before creating the task:
//! let rsp = unsafe { Task::prepare_stack(stack_ptr, STACK_SIZE, entry as u64) };
//! sched.add_task("shell", 5, rsp, stack_top, entry);
//! // In the timer IRQ handler (IRQ 0, after the PICs are remapped —
//! // see README): `match sched.tick() { TickOutcome::Preempt(next) => switch_to(next), _ => {} }`
//! // and `switch_to` is where the kernel calls `context::switch(old_ctx, new_ctx)`.
//! ```

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod context;
pub mod scheduler;
pub mod syscall;
pub mod task;
pub mod timer;

pub use context::{
    enter, prepare_initial_stack, prepare_ring3_stack, ring3_iretq_stub, switch, Context,
    Ring3Frame, RING3_STACK_SLOTS,
};
/// The riscv64 stack layout + `sscratch` offset (Phase 2 of the
/// RISC-V port): the layout function compiles for host tests too,
/// so a drift fails a host test instead of wedging a boot.
#[cfg(any(test, target_arch = "riscv64"))]
pub use context::{
    prepare_initial_stack_riscv, RISCV_INITIAL_STACK_SLOTS, RISCV_TRAP_FRAME_OFFSET,
};
pub use scheduler::{Scheduler, TickOutcome};
pub use task::{OpenFile, Task, TaskId, TaskState, FIRST_FD, MAX_OPEN_FILES};
pub use timer::{Timer, TICK_HZ, TIMESLICE_MS};

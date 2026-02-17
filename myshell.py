import os
import shlex
import signal
import subprocess
import time
import heapq
from dataclasses import dataclass, field
from collections import deque
from typing import Dict, List, Optional, Tuple


IS_WINDOWS = (os.name == "nt")


# -----------------------------
# Deliverable 1: Job Tracking
# -----------------------------
@dataclass
class Job:
    job_id: int
    pid: int
    cmdline: str
    process: subprocess.Popen
    status: str  # "Running", "Stopped", "Done"


# -----------------------------
# Deliverable 2: Simulated Processes
# -----------------------------
@dataclass
class SimProcess:
    pid: int
    name: str
    burst_ms: int
    priority: int = 10
    arrival_ms: int = 0

    # runtime fields (reset before each run)
    remaining_ms: int = field(init=False)
    state: str = field(init=False, default="NEW")  # NEW, READY, RUNNING, DONE

    # metrics
    first_start_ms: Optional[int] = field(init=False, default=None)
    completion_ms: Optional[int] = field(init=False, default=None)
    waiting_ms: int = field(init=False, default=0)
    last_ready_enter_ms: Optional[int] = field(init=False, default=None)

    # FCFS tie-breaker for same priority
    seq: int = field(init=False, default=0)

    def reset_runtime(self):
        self.remaining_ms = self.burst_ms
        self.state = "NEW"
        self.first_start_ms = None
        self.completion_ms = None
        self.waiting_ms = 0
        self.last_ready_enter_ms = None


class Scheduler:
    """
    Internal scheduling simulator for Deliverable 2.
    Supports:
      - Round Robin (RR): configurable quantum
      - Preemptive Priority: heap-based, FCFS tie-breaker
    Uses time.sleep() with a speed factor to simulate CPU time.
    """
    def __init__(self):
        self.processes: List[SimProcess] = []
        self.next_pid: int = 1
        self.seq_counter: int = 1  # for FCFS within same priority

        # last computed clock
        self.clock_ms: int = 0

    def reset_all(self):
        self.processes.clear()
        self.next_pid = 1
        self.seq_counter = 1
        self.clock_ms = 0

    def add_process(self, name: str, burst_ms: int, priority: int = 10, arrival_ms: int = 0) -> SimProcess:
        p = SimProcess(pid=self.next_pid, name=name, burst_ms=burst_ms, priority=priority, arrival_ms=arrival_ms)
        self.next_pid += 1
        p.reset_runtime()
        self.processes.append(p)
        return p

    def list_processes(self) -> List[SimProcess]:
        return sorted(self.processes, key=lambda p: p.pid)

    def _reset_for_run(self):
        self.clock_ms = 0
        self.seq_counter = 1
        for p in self.processes:
            p.reset_runtime()

    def _admit_ready_rr(self, ready: deque, clock_ms: int):
        """
        Move NEW processes whose arrival_ms <= clock_ms into READY queue (RR).
        """
        for p in self.processes:
            if p.state == "NEW" and p.arrival_ms <= clock_ms:
                p.state = "READY"
                p.last_ready_enter_ms = clock_ms
                ready.append(p)

    def _admit_ready_prio(self, heap: List[Tuple[int, int, int]], clock_ms: int):
        """
        Move NEW processes whose arrival_ms <= clock_ms into READY heap (Priority).
        heap key: (priority, seq, pid)
        """
        for p in self.processes:
            if p.state == "NEW" and p.arrival_ms <= clock_ms:
                p.state = "READY"
                p.last_ready_enter_ms = clock_ms
                p.seq = self.seq_counter
                self.seq_counter += 1
                heapq.heappush(heap, (p.priority, p.seq, p.pid))

    def _all_done(self) -> bool:
        return all(p.state == "DONE" for p in self.processes) if self.processes else True

    def _next_arrival(self, clock_ms: int) -> Optional[int]:
        future = [p.arrival_ms for p in self.processes if p.state == "NEW" and p.arrival_ms > clock_ms]
        return min(future) if future else None

    # -----------------------------
    # Round Robin Scheduling
    # -----------------------------
    def run_round_robin(self, quantum_ms: int, speed: float = 0.01, verbose: bool = True):
        """
        RR: each READY process gets up to quantum_ms. If it finishes early, remove it.
        """
        if quantum_ms <= 0:
            raise ValueError("quantum_ms must be > 0")

        self._reset_for_run()
        ready = deque()

        if verbose:
            print(f"\n[RR] Starting Round Robin with quantum={quantum_ms}ms, speed={speed}\n")

        while not self._all_done():
            # admit new arrivals at current time
            self._admit_ready_rr(ready, self.clock_ms)

            if not ready:
                # CPU idle: jump to next arrival if any
                nxt = self._next_arrival(self.clock_ms)
                if nxt is None:
                    break
                if verbose:
                    print(f"[t={self.clock_ms}ms] CPU idle -> advancing time to {nxt}ms (next arrival)")
                self._sleep_sim(nxt - self.clock_ms, speed)
                self.clock_ms = nxt
                continue

            p = ready.popleft()
            p.state = "RUNNING"

            # waiting time: time spent READY since last enqueued
            if p.last_ready_enter_ms is not None:
                p.waiting_ms += (self.clock_ms - p.last_ready_enter_ms)

            # response time: first time scheduled
            if p.first_start_ms is None:
                p.first_start_ms = self.clock_ms

            slice_ms = min(quantum_ms, p.remaining_ms)
            if verbose:
                print(f"[t={self.clock_ms}ms] DISPATCH {p.name}(pid={p.pid}) "
                      f"run={slice_ms}ms rem_before={p.remaining_ms}ms prio={p.priority}")

            # simulate running
            self._sleep_sim(slice_ms, speed)
            self.clock_ms += slice_ms
            p.remaining_ms -= slice_ms

            # after slice, admit any arrivals that happened during this run (at new time)
            self._admit_ready_rr(ready, self.clock_ms)

            if p.remaining_ms <= 0:
                p.state = "DONE"
                p.completion_ms = self.clock_ms
                if verbose:
                    print(f"[t={self.clock_ms}ms] COMPLETE {p.name}(pid={p.pid}) turnaround={p.completion_ms - p.arrival_ms}ms\n")
            else:
                # re-queue
                p.state = "READY"
                p.last_ready_enter_ms = self.clock_ms
                ready.append(p)

        if verbose:
            print("[RR] Finished.\n")

    # -----------------------------
    # Preemptive Priority Scheduling
    # -----------------------------
    def run_priority_preemptive(self, tick_ms: int = 50, speed: float = 0.01, verbose: bool = True):
        """
        Preemptive Priority:
        - Always run highest priority (lower number = higher priority)
        - FCFS tie-breaker for same priority via seq
        - Preemption occurs at tick boundaries when a higher-priority process arrives
        """
        if tick_ms <= 0:
            raise ValueError("tick_ms must be > 0")

        self._reset_for_run()
        heap: List[Tuple[int, int, int]] = []

        if verbose:
            print(f"\n[PRIO] Starting Preemptive Priority with tick={tick_ms}ms, speed={speed}")
            print("[PRIO] Lower number = higher priority.\n")

        current: Optional[SimProcess] = None

        while not self._all_done():
            # admit arrivals at current time
            self._admit_ready_prio(heap, self.clock_ms)

            if current is None:
                # pick next ready
                if not heap:
                    nxt = self._next_arrival(self.clock_ms)
                    if nxt is None:
                        break
                    if verbose:
                        print(f"[t={self.clock_ms}ms] CPU idle -> advancing time to {nxt}ms (next arrival)")
                    self._sleep_sim(nxt - self.clock_ms, speed)
                    self.clock_ms = nxt
                    continue

                _, _, pid = heapq.heappop(heap)
                current = self._get_proc(pid)
                current.state = "RUNNING"

                if current.last_ready_enter_ms is not None:
                    current.waiting_ms += (self.clock_ms - current.last_ready_enter_ms)

                if current.first_start_ms is None:
                    current.first_start_ms = self.clock_ms

                if verbose:
                    print(f"[t={self.clock_ms}ms] DISPATCH {current.name}(pid={current.pid}) "
                          f"prio={current.priority} rem={current.remaining_ms}ms")

            # run current for one tick (or until completion)
            run_ms = min(tick_ms, current.remaining_ms)
            self._sleep_sim(run_ms, speed)
            self.clock_ms += run_ms
            current.remaining_ms -= run_ms

            # admit arrivals that happened up to the new clock time
            self._admit_ready_prio(heap, self.clock_ms)

            if current.remaining_ms <= 0:
                current.state = "DONE"
                current.completion_ms = self.clock_ms
                if verbose:
                    print(f"[t={self.clock_ms}ms] COMPLETE {current.name}(pid={current.pid}) "
                          f"turnaround={current.completion_ms - current.arrival_ms}ms\n")
                current = None
                continue

            # check for preemption: if top of heap has strictly higher priority (smaller number)
            if heap:
                top_prio, _, top_pid = heap[0]
                if top_prio < current.priority:
                    # preempt
                    if verbose:
                        print(f"[t={self.clock_ms}ms] PREEMPT {current.name}(pid={current.pid}) "
                              f"by pid={top_pid} prio={top_prio} (higher priority)")

                    current.state = "READY"
                    current.last_ready_enter_ms = self.clock_ms
                    current.seq = self.seq_counter
                    self.seq_counter += 1
                    heapq.heappush(heap, (current.priority, current.seq, current.pid))
                    current = None
                # else: keep running same current next tick

        if verbose:
            print("[PRIO] Finished.\n")

    def _get_proc(self, pid: int) -> SimProcess:
        for p in self.processes:
            if p.pid == pid:
                return p
        raise KeyError(f"Process pid={pid} not found")

    @staticmethod
    def _sleep_sim(duration_ms: int, speed: float):
        """
        Simulates CPU execution time.
        speed = 1.0 => real-time; speed = 0.01 => 100x faster than real-time (still uses sleep).
        """
        if duration_ms <= 0:
            return
        if speed <= 0:
            return
        time.sleep((duration_ms / 1000.0) * speed)

    # -----------------------------
    # Metrics
    # -----------------------------
    def metrics_table(self) -> str:
        """
        waiting time: total READY time
        turnaround time: completion - arrival
        response time: first_start - arrival
        """
        lines = []
        header = f"{'PID':<4} {'Name':<8} {'Arr(ms)':<8} {'Burst(ms)':<10} {'Prio':<5} {'Wait(ms)':<9} {'Resp(ms)':<9} {'Turn(ms)':<9}"
        lines.append(header)
        lines.append("-" * len(header))

        for p in self.list_processes():
            wait = p.waiting_ms
            resp = (p.first_start_ms - p.arrival_ms) if p.first_start_ms is not None else None
            turn = (p.completion_ms - p.arrival_ms) if p.completion_ms is not None else None

            lines.append(
                f"{p.pid:<4} {p.name:<8} {p.arrival_ms:<8} {p.burst_ms:<10} {p.priority:<5} "
                f"{wait:<9} {str(resp):<9} {str(turn):<9}"
            )

        # averages
        finished = [p for p in self.processes if p.completion_ms is not None]
        if finished:
            avg_wait = sum(p.waiting_ms for p in finished) / len(finished)
            avg_resp = sum((p.first_start_ms - p.arrival_ms) for p in finished if p.first_start_ms is not None) / len(finished)
            avg_turn = sum((p.completion_ms - p.arrival_ms) for p in finished) / len(finished)
            lines.append("")
            lines.append(f"Averages -> Wait: {avg_wait:.2f}ms, Response: {avg_resp:.2f}ms, Turnaround: {avg_turn:.2f}ms")

        return "\n".join(lines)


# -----------------------------
# Shell (Deliverable 1 + 2)
# -----------------------------
class MiniShell:
    def __init__(self):
        # Deliverable 1 jobs (external background processes)
        self.jobs: Dict[int, Job] = {}
        self.next_job_id: int = 1

        # Deliverable 2 scheduler
        self.sched = Scheduler()

    def run(self):
        while True:
            self._reap_done_jobs()

            try:
                prompt = f"{os.getcwd()} $ "
                line = input(prompt).strip()
            except KeyboardInterrupt:
                # Ctrl+C at prompt should not exit shell
                print()
                continue
            except EOFError:
                print()
                break

            if not line:
                continue

            try:
                self.execute_line(line)
            except SystemExit:
                print("Exiting shell...")
                break

    def execute_line(self, line: str):
        background = line.endswith("&")
        if background:
            line = line[:-1].strip()

        try:
            parts = shlex.split(line)
        except ValueError as e:
            print(f"Parse error: {e}")
            return

        if not parts:
            return

        cmd = parts[0]
        args = parts[1:]

        if self._is_builtin(cmd):
            self._run_builtin(cmd, args)
            return

        self._run_external(parts, line, background)

    # -----------------------
    # Built-ins
    # -----------------------
    def _is_builtin(self, cmd: str) -> bool:
        return cmd in {
            # Deliverable 1
            "cd", "pwd", "exit", "echo", "clear",
            "ls", "cat", "mkdir", "rmdir", "rm", "touch",
            "kill", "jobs", "fg", "bg",
            # Deliverable 2
            "addproc", "procs", "resetprocs", "rr", "prio", "metrics"
        }

    def _run_builtin(self, cmd: str, args: List[str]):
        try:
            # Deliverable 1 built-ins
            if cmd == "cd":
                self._cmd_cd(args)
            elif cmd == "pwd":
                self._cmd_pwd()
            elif cmd == "exit":
                raise SystemExit
            elif cmd == "echo":
                self._cmd_echo(args)
            elif cmd == "clear":
                self._cmd_clear()
            elif cmd == "ls":
                self._cmd_ls(args)
            elif cmd == "cat":
                self._cmd_cat(args)
            elif cmd == "mkdir":
                self._cmd_mkdir(args)
            elif cmd == "rmdir":
                self._cmd_rmdir(args)
            elif cmd == "rm":
                self._cmd_rm(args)
            elif cmd == "touch":
                self._cmd_touch(args)
            elif cmd == "kill":
                self._cmd_kill(args)
            elif cmd == "jobs":
                self._cmd_jobs()
            elif cmd == "fg":
                self._cmd_fg(args)
            elif cmd == "bg":
                self._cmd_bg(args)

            # Deliverable 2 built-ins
            elif cmd == "addproc":
                self._cmd_addproc(args)
            elif cmd == "procs":
                self._cmd_procs()
            elif cmd == "resetprocs":
                self._cmd_resetprocs()
            elif cmd == "rr":
                self._cmd_rr(args)
            elif cmd == "prio":
                self._cmd_prio(args)
            elif cmd == "metrics":
                self._cmd_metrics()

        except Exception as e:
            print(f"{cmd}: {e}")

    # ----- Deliverable 1 commands -----
    def _cmd_cd(self, args: List[str]):
        target = args[0] if args else os.path.expanduser("~")
        os.chdir(target)

    def _cmd_pwd(self):
        print(os.getcwd())

    def _cmd_echo(self, args: List[str]):
        print(" ".join(args))

    def _cmd_clear(self):
        os.system("cls" if IS_WINDOWS else "clear")

    def _cmd_ls(self, args: List[str]):
        path = args[0] if args else "."
        try:
            entries = os.listdir(path)
            entries.sort()
            for name in entries:
                print(name)
        except FileNotFoundError:
            print(f"ls: cannot access '{path}': No such file or directory")

    def _cmd_cat(self, args: List[str]):
        if not args:
            print("cat: missing filename")
            return
        filename = args[0]
        try:
            with open(filename, "r", encoding="utf-8") as f:
                print(f.read(), end="")
        except FileNotFoundError:
            print(f"cat: {filename}: No such file")

    def _cmd_mkdir(self, args: List[str]):
        if not args:
            print("mkdir: missing directory name")
            return
        os.mkdir(args[0])

    def _cmd_rmdir(self, args: List[str]):
        if not args:
            print("rmdir: missing directory name")
            return
        os.rmdir(args[0])

    def _cmd_rm(self, args: List[str]):
        if not args:
            print("rm: missing filename")
            return
        os.remove(args[0])

    def _cmd_touch(self, args: List[str]):
        if not args:
            print("touch: missing filename")
            return
        filename = args[0]
        with open(filename, "a", encoding="utf-8"):
            os.utime(filename, None)

    def _cmd_kill(self, args: List[str]):
        if not args:
            print("kill: missing pid")
            return
        pid = int(args[0])
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            print(f"kill: ({pid}) - No such process")
        except PermissionError:
            print(f"kill: ({pid}) - Permission denied")

    def _cmd_jobs(self):
        self._reap_done_jobs()
        for job_id, job in sorted(self.jobs.items()):
            print(f"[{job_id}] {job.pid} {job.status}\t{job.cmdline}")

    def _cmd_fg(self, args: List[str]):
        if not args:
            print("fg: missing job_id")
            return
        job_id = int(args[0])
        job = self.jobs.get(job_id)
        if not job:
            print(f"fg: job {job_id} not found")
            return

        print(job.cmdline)
        job.status = "Running"

        try:
            job.process.wait()
        except KeyboardInterrupt:
            self._interrupt_process(job.process)
            print()

        job.status = "Done"
        self._reap_done_jobs()

    def _cmd_bg(self, args: List[str]):
        # Windows limitation for true stop/resume job control
        if IS_WINDOWS:
            print("bg: resume stopped jobs is not fully supported on Windows")
            return
        if not args:
            print("bg: missing job_id")
            return
        job_id = int(args[0])
        job = self.jobs.get(job_id)
        if not job:
            print(f"bg: job {job_id} not found")
            return
        try:
            os.killpg(os.getpgid(job.pid), signal.SIGCONT)
            job.status = "Running"
            print(f"[{job.job_id}] {job.pid} resumed in background")
        except ProcessLookupError:
            print("bg: process not found")

    def _run_external(self, parts: List[str], cmdline: str, background: bool):
        try:
            if IS_WINDOWS:
                proc = subprocess.Popen(parts, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            else:
                proc = subprocess.Popen(parts, preexec_fn=os.setsid)
        except FileNotFoundError:
            print(f"{parts[0]}: command not found")
            return

        if background:
            job_id = self.next_job_id
            self.next_job_id += 1
            self.jobs[job_id] = Job(job_id, proc.pid, cmdline, proc, "Running")
            print(f"[{job_id}] {proc.pid}")
        else:
            try:
                proc.wait()
            except KeyboardInterrupt:
                self._interrupt_process(proc)
                print()

    def _interrupt_process(self, proc: subprocess.Popen):
        try:
            if IS_WINDOWS:
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                except Exception:
                    proc.terminate()
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _reap_done_jobs(self):
        done_ids = []
        for job_id, job in self.jobs.items():
            if job.process.poll() is not None:
                job.status = "Done"
                done_ids.append(job_id)

        for job_id in done_ids:
            job = self.jobs[job_id]
            print(f"\n[{job_id}] Done\t{job.cmdline}")
            del self.jobs[job_id]

    # ----- Deliverable 2 commands -----
    def _cmd_addproc(self, args: List[str]):
        """
        addproc <name> <burst_ms> [priority] [arrival_ms]
        - arrival_ms is relative to scheduler start time (t=0)
        """
        if len(args) < 2:
            print("Usage: addproc <name> <burst_ms> [priority] [arrival_ms]")
            return
        name = args[0]
        burst_ms = int(args[1])
        priority = int(args[2]) if len(args) >= 3 else 10
        arrival_ms = int(args[3]) if len(args) >= 4 else 0

        p = self.sched.add_process(name, burst_ms, priority, arrival_ms)
        print(f"Added: pid={p.pid} name={p.name} burst={p.burst_ms}ms prio={p.priority} arrival={p.arrival_ms}ms")

    def _cmd_procs(self):
        procs = self.sched.list_processes()
        if not procs:
            print("(no simulated processes)")
            return
        for p in procs:
            print(f"pid={p.pid} name={p.name} burst={p.burst_ms}ms prio={p.priority} arrival={p.arrival_ms}ms")

    def _cmd_resetprocs(self):
        self.sched.reset_all()
        print("Cleared all simulated processes.")

    def _cmd_rr(self, args: List[str]):
        """
        rr <quantum_ms> [speed]
        """
        if len(args) < 1:
            print("Usage: rr <quantum_ms> [speed]")
            return
        quantum_ms = int(args[0])
        speed = float(args[1]) if len(args) >= 2 else 0.01

        self.sched.run_round_robin(quantum_ms=quantum_ms, speed=speed, verbose=True)
        print(self.sched.metrics_table())

    def _cmd_prio(self, args: List[str]):
        """
        prio [tick_ms] [speed]
        """
        tick_ms = int(args[0]) if len(args) >= 1 else 50
        speed = float(args[1]) if len(args) >= 2 else 0.01

        self.sched.run_priority_preemptive(tick_ms=tick_ms, speed=speed, verbose=True)
        print(self.sched.metrics_table())

    def _cmd_metrics(self):
        print(self.sched.metrics_table())


if __name__ == "__main__":
    MiniShell().run()

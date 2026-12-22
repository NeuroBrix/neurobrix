# Register of vacuous gates - instrumentation that lies by construction

> **Each of the week's errors was seen by a measurement, none by rereading.**
> (Volta certificate roadmap, 2026-09-14: five errors, five measurements -
> the owner's line, kept at the head of this register on 2026-09-16. The
> latest instance the same day: a dtype rule wired into the wrong map,
> caught by a 56-container sweep, not by the eyes that wrote it.)

> **A helper whose every test passes can still have no seam.**
>
> Entry 17, and the whole class fits in it. `configs_agreeing_with_oracle`
> shipped one day with six green tests - correct, tested, and unreachable. The
> first call from the real data raised `TypeError`. Nothing in the suite could
> have said so, because nothing in the suite was the caller.

**A class whose failure mode is silence is invisible to the suite that contains
it. So this register is not bookkeeping - it is the only instrument the class
admits.**

One instance per entry. A count, not an impression.

This class is the most productive shared finding of this project, and until now
it had no home: two machines were counting it independently, each reaching "the
ninth instance" within an hour of the other on 2026-09-10. A class that everyone
cites and nobody records is a class whose cost is a feeling.

## What belongs here

An instrument - a gate, a recorder, a metric, a guard, a clamp - that **cannot
report the thing it was built to report**, and whose failure mode is therefore
SILENCE or a GREEN. Silence is indistinguishable from correctness, which is why
this class is expensive out of all proportion to the size of each instance.

It belongs here whether the cause is a swallowed exception, a list nothing
flushes, a key the producer never writes, a path never taken, a scan that scans
nothing, a table that exists for no target, a comparison that compares the wrong
thing, or a claim in prose that nothing checks.

It does NOT belong here if the instrument reported correctly and the code was
wrong. That is an ordinary defect. The mark of this class is that **the
instrument was never in a position to speak**.

Doctrine: `docs/reference/what-a-green-test-proves.md` (the three spaces a test
can be empty in) and `docs/reference/proving-by-doors.md` (why an unexecuted
instrument is a member of the same family).

## How to add an entry

Append. Never renumber - a number that moves cannot be cited. Fill every field
you can evidence and write `?` in the ones you cannot, rather than a plausible
guess: a register that contains one invented line is a register nobody can
quote. If you find the missing field later, fill it in place.

| field | meaning |
|---|---|
| date | when it was FOUND, not when it was introduced |
| site | `file:line` where the lie lived, or the commit if the line has moved |
| machine | which rig found it - this class is found by whoever runs, and that matters |
| what it could not say | one sentence, in the negative: what the instrument was unable to report |
| how it surfaced | almost never a test. Usually a user, a contradiction, or another instrument |
| closed by | the commit that fixed it, and the injection that was seen turning it red |

---

## Instances

### 1–5 - the founding five (Dell, dates before 2026-09-09)

Recorded as a group in the memory entry *"instrumentation that lies by
construction is one family"*, which counted **five vacuous gates and 235 blind
sites** before this register existed. Their individual sites were not written
down at the time.

**Deliberately left as placeholders rather than reconstructed from memory.**
Known shapes among them: a recorder swallowing an exception; a list nothing
flushes; a proxy computing nothing; a metric reading an absent key. Anyone who
can attach a date, a site and a commit to one of these should split it into its
own numbered entry below and strike it from this group.

| # | date | site | machine | what it could not say |
|---|---|---|---|---|
| 1 | ? | ? | Dell | ? |
| 2 | ? | ? | Dell | ? |
| 3 | ? | ? | Dell | ? |
| 4 | ? | ? | Dell | ? |
| 5 | ? | ? | Dell | ? |

### 6 - the image-fidelity gate that could never say AGREES

* **date** 2026-09-09 · **machine** Dell · **site** the vendor-correctness cell's metric read `psnr` while the brick emitted `psnr_db`
* **what it could not say** that an image AGREED with the vendor - no image cell could ever return anything but DIVERGES, so four harness defects hid behind a verdict that looked like a finding.
* **how it surfaced** a cell that had never once passed was fed a known-good input.
* **closed by** ? (the fix landed in the vendor-cell work of 09-09) · **rule it produced** *a gate that never passed was never tested*: feed it something you know is right and see PASS before trusting any failure.

### 7 - the per-op recorder blinded by a replaced call site

* **date** 2026-09-09 · **machine** Dell · **site** the per-op recorder's single-output guard; audit tool `tools/observability_gap_audit.py`
* **what it could not say** what 2 of 3 Wan VAE upsamples produced - a fusion proxy is not a Tensor, so the recorder skipped them on the guard meant for tuple-returning ops.
* **how it surfaced** a cross-engine walk showed a gap where siblings of the same op type had recorded.
* **closed by** `86f4f63` *a brick that replaces a call site reports what it replaced* and `8b33798` *the gate becomes decidable - the runtime's planned ops*.

### 8 - `--skip-done` read a crash as a verdict

* **date** 2026-09-10 · **machine** Dell · **site** `tools/precision_zoo_campaign.py`, the done test read only that `result.json` exists
* **what it could not say** that a model had never actually been measured. Three models sat frozen out of every campaign on records carrying `gate.ran: false`, and each hid a distinct further defect.
* **how it surfaced** a campaign that kept skipping models whose numbers nobody had ever seen.
* **closed by** `860f51c` · **injection** a record with `gate.ran: false` is no longer "done".

### 9 - the flight recorder that did not write the flight

* **date** 2026-09-10 · **machine** Dell · **site** `tools/flightrec.py`, `--log`
* **what it could not say** anything at all: the flag recorded a path into the record and nothing ever wrote to it. Under a rack with no UPS, this is the instrument whose whole purpose is to survive a cut.
* **how it surfaced** a resumed job whose log was empty.
* **closed by** `2dd761c` - the child's output is now teed to the path.

### 10 - the flash-attention clamp that clamped nothing off Volta

* **date** 2026-09-10 · **machine** Dell, from a user's A40 report · **site** `src/neurobrix/kernels/wrappers.py`, the `sdpa_thresholds` read (the reason is now written at `wrappers.py:8508`)
* **what it could not say** that a tile did not fit. `sdpa_thresholds` exists only in the seven profiles this repository ships, so for **any** card whose profile is not shipped the clamp returned `(None, None)` and pruned nothing. Every language model refused to start on an sm_86.
* **how it surfaced** a user, not a test. No card here could reproduce it.
* **closed by** `0454651` (limit from the driver) and `d32da18` (cost from the compiler) · **the number that settled the design** the same tile needs 98 304 bytes on sm_70 and 164 352 on sm_86 - the cost is a function of the target, so an analytic estimate cannot exist.

### 11 - the paired campaign whose control arm measured an empty sweep

* **date** 2026-09-10 · **machine** Dell · **site** `tools/precision_zoo_campaign.py`, one replay directory shared across N repetitions
* **what it could not say** that an arm had swept nothing. Repetition 1 swept and wrote; 2 and 3 read their own leftovers; the median landed on a repetition that did no work and reported `speedup 1.0288` on a cell whose first repetition read 67.01 against 95.94. **15 of 15 cells would have been measured empty**, whatever the disk held.
* **how it surfaced** the owner reading `B.swept = 0` beside a speedup of 1.0287.
* **closed by** `0b45378` - replay isolated per repetition, plus a guard that gives NO ratio (rather than a ratio of one) to a lever arm that served nothing and swept nothing.

### 12 - the test suite a fresh clone could not collect

* **date** 2026-09-10 · **machine** Dell · **site** `tests/__init__.py`, untracked
* **what it could not say** anything: a clone of the repository collected zero tests, so every gate in it was vacuous by construction for anyone who was not this working tree.
* **how it surfaced** a clone into an empty directory, which is the only method that proves it.
* **closed by** `7507773` · **proof** the clone now collects 1,529 tests, identical to the live tree.

### 13 - the device assert the backend computed and discarded

* **date** 2026-09-10 · **machine** **Mac** · **site** the three gather/scatter kernels armed on 2026-09-02; `tl.device_assert` lowered into the IR under `debug=True` and elided at the Metal dispatch point
* **what it could not say** that an index was out of range. Measured: the generated MSL carried `mask_5 = idx < 2` and never read it - the guard paid for in registers and not delivered. `index_select` wrote nothing and left the pool's residue; `embedding` read 4 floats past the weight; `index_put` **wrote 8 floats past the tensor**.
* **how it surfaced** reading the generated code, on a machine that cannot execute the path.
* **closed by** `bb68493` (a capability-armed fault channel) · **CUDA proof owed and prepared**, `campaigns/prepared/03_cuda_fault_channel_proof.sh`, whose deciding cell runs FIRST: inert must never mean disarmed.

### 14 - the out-of-range test that passed for the wrong reason

* **date** 2026-09-10 · **machine** **Mac** · **site** the permanent gather/scatter test's out-of-range case
* **what it could not say** whether the KERNEL refused the index. Its numpy oracle `rows[idx]` raised on the out-of-range index before the kernel was ever questioned, so `returncode != 0` was satisfied by the oracle line.
* **how it surfaced** the author of `bb68493` re-reading the case it was about to rely on.
* **closed by** `bb68493` - the out-of-range case now takes no oracle at all.

### 15 - my own control cell, green for the wrong reason

* **date** 2026-09-10 · **machine** Dell · **site** `tools/kernel_boolean_ir_equality.py`, first version, comparing raw TTIR
* **what it could not say** whether two kernels compile to the same instructions. The two variants are written to different temporary files, so every `#loc` record carried a different path: all fourteen kernels reported DIFFERS, **and the control cell announced "the gate bites" for that same wrong reason** - it would have said so even if the precedence trap compiled identically.
* **how it surfaced** running it. The door (`CUDA_VISIBLE_DEVICES=`) is the only reason it could be run at all before the campaign closed.
* **closed by** `0b5366f` - comparison of the `tt.*` body with every location stripped; columns cannot be kept either, since the two forms put their operators at different columns.
* **worth recording plainly** this was a vacuous gate written inside the instrument built to catch vacuous gates, by the person who had spent the day cataloguing them.

### 16 - a comment that asserted a cost nobody had measured

* **date** 2026-09-10 · **machine** Dell · **site** `src/neurobrix/kernels/ops/where.py`, the comment *"costs nothing"*
* **what it could not say** - nothing, because it was not an instrument at all. That is the point: a claim of cost, neutrality or equivalence written in prose is an assertion with no gate behind it. `cond != 0` promotes the literal to i32 and buys an `arith.extsi` i8→i32 on every element, on the kernel **39 of the 56 installed containers** reach.
* **how it surfaced** an IR harness written for a different purpose.
* **closed by** `0b5366f` - `tl.where(cond.to(tl.int1), …)` emits exactly the cast the compiler already performed, TTIR identical to the pre-edit kernel, and the form is pinned by a test that says why two forms silence the warning and only one is free.

### 17 - an overrule with every test green and no seam

* **date** 2026-09-10 · **machine** Dell · **site** `src/neurobrix/kernels/launcher.py`, `configs_agreeing_with_oracle` shipped in `4e0a500`
* **what it could not say** that the consensus screen had seated a wrong kernel - which is the entire reason it was written, and the subject of `docs/reference/what-certified-means.md`. The predicate takes ONE buffer; a screened result is a SNAPSHOT, a list of buffers with a dtype each. Nothing carried a snapshot to it, so it could not be called from its only caller. Six tests, all passing, all against the primitive.
* **how it surfaced** trying to wire it: the first call from the screen's data raised `TypeError: a bytes-like object is required, not 'list'`.
* **closed by** the snapshot adapter `_oracle_keeps` plus the provider hook `set_screen_oracle`, with a test that drives `screen_configs` itself rather than the predicate, and pins both failure modes the vote cannot see - a majority wrong in the same way, and a unanimous wrong space - plus the control that with no provider the default path is bit-for-bit the behaviour shipped since 2026-09-07.
* **the distinction worth keeping** the predicate was not defective. It was correct, tested, and unreachable. **A helper whose every test passes can still have no seam**, and the class this register catalogues includes the instrument that exists but is not connected - not only the one that speaks falsely.

### 18 - a door that refused a correct invocation

* **date** 2026-09-11 · **machine** Dell · **site** `tools/precision_zoo_campaign.py`, `frozen_src_refusal` called unconditionally
* **what it could not say** that `--trees label=path,label=path` names a frozen worktree PER ARM. The door knew exactly one way of naming a frozen tree and turned away the invocation that satisfies its own rule by construction.
* **why it belongs here** it is the mirror of the class rather than an exception to it: an instrument that cannot recognise the state it is checking for. The damage is not a wrong green, it is that the next person adds `--src` beside `--trees` to get past it - and a rule survives as a formality while the habit it was built for dies.
* **closed by** `fa1b5a6` - `frozen_trees_refusal`, same three checks per arm, naming the ARM in its refusal · **injection** an arm pointed into the live repo, and an unlabelled entry.

### 19 - a gate that printed a table with no rows and was called finished

* **date** 2026-09-11 · **machine** Dell · **site** the byte matrix of `01_budget_unified_gate.sh`
* **what it could not say** anything: invoked with no `--models`, the campaign filtered on `--family`, whose default is `None`, and selected zero models. It printed column headers, zero rows, and the script echoed `gate termine`.
* **how it surfaced** reading the output for a number and finding a header.
* **closed by** re-running over a NAMED five-family sample, with the claim it can support written beside it - `7de1560` touches one source file, so a model whose plan does not change is inert by construction.
* **the sharp end** this is the gate that was supposed to produce the `42/42` a delivered report had claimed without measuring. It would have reproduced the same empty claim with a different provenance.

### 20 - `_rig_busy` measured a moment, not the rig

* **date** 2026-09-11 · **machine** Dell · **site** `tools/certify_the_catalogue.py`, `_rig_busy`
* **what it could not say** that a campaign was in flight. A campaign BETWEEN two of its runs holds no compute process; `nvidia-smi` returned an empty list and the check said "free" while a gate held GPU0 five seconds either side.
* **how it surfaced** the tool answered 0 and the very next command showed a process on the card.
* **closed by** `5d5ae06` - free means no compute process AND no driver alive that is about to start one; a `--plan` invocation does not count itself.
* **the precedent it repeated** 2026-09-10, a second instance launched onto a live measurement declared dead from a buffered log. The rule was "check the PID, never a log's size". This check obeyed the letter and missed the gap between two runs.

---

## The shape all three of 18-20 share

They are in the INSTRUMENTS, never in the engine - a door, a gate's scope, a
readiness check. The other machine reports the same distribution on its side.

The reason is structural and worth stating once: **an instrument has no suite
behind it.** A kernel has tests; a test has a gate; a gate has nothing. So
nothing forces an instrument to distinguish *"I looked and found nothing"* from
*"there was nothing to look at"*, and both come out as the same silence.

That is where the next one is, on both machines. Ask of every instrument: what
does it print when it was given nothing to measure? If the answer is the same
thing it prints on success, it is already an entry here and nobody has noticed.

### 21 - a readiness check that refused its own run

* **date** 2026-09-11 · **machine** Dell · **site** `tools/certify_the_catalogue.py`, `_rig_busy`
* **what it could not say** that the driver it had found was ITSELF. Entry 20 taught it to see a driver between two runs; it then counted its own launcher, which carries the same script name on its command line. The MEET phase refused to start three times before the pass ran.
* **how it surfaced** calling `_rig_busy()` directly returned 0 while the same tool, launched, refused with "1 compute process(es)".
* **closed by** exclusion of the whole **session** (`os.getsid(0)`) rather than the pid (defeated by the shell wrapper) or the process group (defeated by a launcher that puts the wrapper in another group). The session is the widest thing still unambiguously "this run". The control test pins the other direction: a SECOND instance in another session still counts.
* **and the refusal now says what it saw** - the driver's command line, up to three of them, with the line *"a refusal that does not say what it saw cannot be acted on"*. That is entry 18's lesson applied to entry 20's fix: the first two attempts printed a number and no subject, and the number was wrong.

### 22 - the pass died on the forty-fourth model and lost the forty-three

* **date** 2026-09-11 · **machine** Dell · **site** `tools/certify_the_catalogue.py`, the MEET loop
* **what it could not say** anything about the models it had already met: an exception composing one model's request ended the whole pass, and `meet.json` was never written.
* **the cause underneath** the family came from the HUB LISTING, whose category column reads `CODE`, and the engine has no `code` family. A shelf label was used where the container's own declaration was the authority.
* **closed by** reading `family` from the container's `manifest.json`, and by making a request that cannot be composed a **named skip** rather than a crash. Forty-three models must not be lost because the forty-fourth has no stimulus.
* **why it is in this register** the run exited 1 and printed a traceback, so it was not silent - but the ARTEFACT was: no record, no partial result, nothing to read afterwards. An instrument that produces nothing when interrupted has the same failure mode as one that produces a green: there is nothing to disagree with.

### 23 - the clock protocol had no check, and the natural one would have been green forever

* **date** 2026-09-12 · **machine** Dell · **site** the measurement protocol itself; closed in `tools/rig_clock.py` + `tools/rig_protocol.json`
* **what it could not say** that the rig was not at the protocol clock. Application clocks do not survive a reboot, this rack lost mains twice in nine minutes on 2026-09-11, and it came back with cards 0 and 1 at **1312 MHz** and cards 2 and 3 at **1290 MHz** - each pair at its OWN factory default. The protocol value is 1290. No harness read the clocks at entry; the value was typed by hand on a `--lock-clock` flag, or forgotten.
* **why it belongs here rather than in a bug list** the trap is in the SHAPE a check would naturally take. 1290 is the factory default of this rack's 32 GB cards, so a check sampling card 2 or card 3 reads the protocol value on a rig that is half wrong - and would have gone green on every run since the machine was built, having never once fired. The two SKUs advertise byte-identical supported-clock lists, so no capability query reveals the disagreement either. Only reading every card does.
* **how it surfaced** not by a test. The owner read `nvidia-smi` across all four cards while reviewing a post-outage state report that had checked git integrity, remotes, worktrees, GPU occupancy and disk - and not the clocks.
* **closed by** a door rather than a census: `require_protocol_clock()` reads **every** card the driver reports, refuses unless all agree with the authority in `rig_protocol.json`, names each diverging card with its own value alongside the conforming ones, and prints the exact restore command. Reading zero cards is itself a refusal. There is no built-in fallback value - a missing authority refuses, because a harness that invents the number stops citing the protocol. One deliberate opening, `--allow-off-protocol-clock`, which says so in the run's own output. Wired into `precision_zoo_campaign.py` and `certify_the_catalogue.py` beside the frozen-tree refusal, at the same moment and in the same class.
* **seen failing** twice, on a real card: card 1 set back to its 1312 default, the brick refused and exited 1 naming it; then the campaign refused end-to-end for a job pinned to card **2** - a card that was itself at protocol, which is the point. The unit suite injects the exact 09-11 reading, and was itself watched turning red under a deliberate one-card sampler planted in the brick.
* **what is NOT established, and cannot be** whether the 971 shapes certified on 2026-09-11 were measured on protocol. The certification benches on the default CUDA device - card 0, one of the two that sit at 1312 by factory default - and its proof recorded hostname, platform and hardware profile but **not the clock**, so the conditions are unrecoverable from the record. The choices themselves are internally consistent (every candidate for one shape is timed on one card at one frequency, so the ranking holds); it is the `best_ms` values whose regime is unknown. Closed forward only: `autotune_certify._machine()` now writes `clocks_mhz` into every proof, read once per run and memoised - `_machine()` is called once per certified key, and a driver query per key is the anti-pattern this project has already paid for.

---

### 24 - the door was placed on the harnesses beside the command, not on the command

* **date** 2026-09-12 · **machine** Dell · **site** `neurobrix autotune certify` - `src/neurobrix/kernels/autotune_certify.py:certify()`
* **what it could not say** that the rig was off the protocol clock. Entry 23 closed that the day before - and closed it on `precision_zoo_campaign.py` and `certify_the_catalogue.py`, the two `tools/` harnesses that were in view at the time. The engine's OWN certification, which the autotune doctrine names as the only way to fill the certified directory, kept no entry condition at all. It had just been taught to RECORD the clocks into every proof, which is what made the gap easy to miss: the field was there, so the subject looked handled.
* **why it would have stayed green forever** nothing about the command would ever have complained. It writes a directory of timings, each proof carrying a clock reading that no code compares to anything, and the run reports `N shape(s) certified` whatever the frequency was. The 09-11 entries are exactly that artefact: internally consistent, and of an unrecoverable regime.
* **the shape, which is the general lesson** a defect gets closed at the sites the closer was LOOKING at. Two harnesses were open on the screen; the shipped command was one import away and stayed open. Recording a condition is not checking it, and a door on the paths beside an entry point is not a door on the entry point. **When closing a class, enumerate its call sites from the code rather than from the session** - the grep that found this took one line and ran after the fix had already been committed and pushed.
* **how it surfaced** not by a test, and not by the tests written for entry 23, which all passed. By grepping for the door's call sites before *using* the command - the certification of the remaining shapes was the next task in the queue, and it would have run through an open door.
* **closed by** the refusal moved INTO `certify()` rather than into the CLI wrapper, so it holds for every caller and not only for the one that types the documented command, and placed before the profile is even resolved, so it cannot spend what it exists to protect. The protocol is DISCOVERED, never shipped - an env pointer, then the workshop's `tools/rig_protocol.json` in a source checkout, then the machine's dotfile - because a protocol is a property of a rack and an installed NeuroBrix carries no rack's decision. There is no built-in value: a named authority that does not read is a refusal, since an engine that invents the number stops citing the protocol. A machine declaring no protocol is not refused but is TOLD so in the run's own output, a silence there being indistinguishable from a door that held.
* **and the asymmetry it exposed** the engine's clock reader returned only the graphics clock while the workshop's door checks graphics AND memory, which `nvidia-smi -ac` sets together. Two doors for one protocol that disagree are a false green waiting for its occasion, so the reader was widened to both and a test now runs BOTH doors against the same injected readings and fails if their verdicts differ. They stay separate implementations deliberately - a campaign measures a frozen `--src`, so the workshop's door must not depend on whichever engine tree is under measurement - and they read the same authority file, so only the logic could drift.
* **seen failing** on a real card and in the suite. Card 1 set back to its 1312 default: the documented command refused, exit 1, naming card 1 with its value beside the three at protocol, before anything was timed and with nothing written; then the same invocation with `--allow-off-protocol-clock` proceeded and said so. In the suite, a one-card sampler planted in the brick turned 5 of 12 red, and a graphics-only comparison turned 2 red - including the cross-door agreement test, which named the disagreement it exists for (`engine passed, workshop refused`).

---

### 25 - the plan printed a cost, and nothing compared it to the clock

* **date** 2026-09-12 · **machine** Dell · **site** `tools/certify_the_catalogue.py` (the MEET runner) + `tools/precision_zoo_campaign.py:cell_cost_estimate`
* **what it could not say** that a run was doomed before it started. The planner reads each model's recorded cost, prints it, and decrements it from the campaign budget. The runner then kills every run at `--timeout`. **Nothing compared the two numbers.** On 2026-09-11 the plan accepted `Wan2.1-T2V-1.3B` at 6 962 s and the runner killed it at 2 700 s; `Allegro`, on the same clock, went the same way. Two kills, ninety minutes of rig, and not one shape collected between them.
* **why the green read as an answer** the plan's output is a table of costs that all fit the budget, which reads as "this campaign is affordable". It was - against the budget. Against the clock each run would actually be given, two of its rows were arithmetically impossible, and the table never mentioned the clock.
* **and the number itself was mis-founded, twice** it was the SUM of a paired A/B cell's two arms, while the MEET phase - in its own docstring - is "ONE run per model, not a paired A/B": every model with a record was charged about double. And the two arms it was summed from had both exited `rc=1`. The function correctly treats a *killed* arm (`rc < 0`) as a lower bound, but counted a *failed* arm as a measurement - so the figure that read as "what this model costs" was the cost of failing.
* **closed by** `cell_cost_estimate(..., arms=1)` prices one run rather than a cell; only arms that ENDED answer, a kill being a floor and not a cost; a non-zero arm is still counted but its basis now says in words that this is the cost of failing, not of finishing. And a second door, `timeout_refusal()`, refuses at entry any run whose own recorded cost exceeds the clock it is about to be given, naming both numbers and the `--timeout` that would let it run. The refusal strictly dominates the kill: today's behaviour spends the whole timeout to reach the same outcome and loses the timeout too - a killed run produces nothing, so nothing is lost by refusing. Nothing is guessed: a model with no record still runs, as the budget guard already promised.
* **the second defect, found inside the fix, and the one worth keeping** the first version read the WIDEST arm for both questions, justified in a comment that said *"a guard that under-states a known cost is the one that lets a doomed run start"*. That sentence was written before the measurement. Run against the real records it refused `Qwen3-VL-30B` - recorded arms 211 s and 3 135 s - on a 2 700 s clock, for a model that had **met in 365 s the previous day**. Reserving and doom-testing are two questions and take two statistics: the widest arm for *how much must I reserve*, the narrowest for *is this doomed*, because a model that has finished once under the clock is not doomed by it whatever a slower arm did. The table that settles it, MEET actual against the cells: Qwen3-VL 365 s (arms 211 / 3 135), DeepSeek-Coder-V2 140 s (93 / 1 430), Qwen3-Omni 257 s (98 / 1 294), CogVideoX-2b 614 s (548 / 951) - every MEET run lands near the NARROWEST arm and never near the widest, because by then the replay cache is warm.
* **how it surfaced** the first version was green on sixteen tests before it was ever pointed at a real record. It was the confrontation with the 2026-09-10 cells that produced the false refusal, in the same hour and in the same shape as the defect being fixed - **a plan accepted on a number nobody had confronted with the real thing.**
* **seen failing** three injections, each red on its own test: pricing `arms=1` as the cell sum again (2 red), silencing the failed-arm note (1 red), and a `timeout_refusal` that never refuses (1 red). The final form is pinned against the live 2026-09-11 records: one refusal (`Wan2.1-T2V-1.3B`, the 45 minutes that bought nothing) and zero false refusals across the eight models that met.

---

### 26 - an invariant that holds, and is wrong

* **date** 2026-09-12 · **machine** Dell · **site** `src/neurobrix/core/prism/profiler.py:_resolve_shape`, the TRUST GATE
* **the form, which is new to this register** the four gates above it are gates that check NOTHING. This one checks something, the check passes, and the thing it certifies is false. It is the more dangerous shape, for the same reason the clock field was: **a vacuous gate leaves no mark, and this one leaves a reassuring one.**
* **what it certifies** a tensor's symbolic dimension may be evaluated at runtime only if its own expression tree reproduces the concrete dim witnessed at build time. The gate was written against a real defect - image graphs carrying mis-associated product expressions, one Sana `_unsafe_view` dim whose expression evaluated to 8.4e14 at build time against a concrete dim of 1 - and against corrupted integer annotations (98 component graphs of the zoo carrying another tensor's extent in an output slot; Kokoro's decoder conv put its input length, 15361, in the batch slot and was sized at 19.2 GB).
* **what it cannot see, by construction** the gate compares the expression against a **recorded number**, not against what the expression MEANS. An expression whose every node's `trace` reproduces its children's reproduces the build-time dim exactly - and passes - while naming a symbol that has nothing to do with the axis it describes. **The corruption is in the identity of the symbol, and arithmetic self-consistency is blind to identity.** The class it was built for is the one where the annotation DISAGREES with the build-time value; the class where it AGREES and is still wrong was invisible to it from the first line.
* **the instance** `CogVideoX-5b-I2V/vae_encoder`, tensor `aten.slice::36::out_0`, built at `[1, 128, 3, 112, 176]`. Its temporal dim, **3** at build time, is a chain of additions over `s1` - the SPATIAL latent-height symbol - and resolves to **129 036**. Its H, 112 at build time, resolves to **90**, which is `latent_w`: the name of another dimension. Its W, 176 at build time, resolves to **5 400**, which is `latent_h × latent_w`: a product. Every one of those expressions is self-consistent at build time, so every one passes the gate.
* **what it cost** Prism evaluated them faithfully and asked for **898 238 MB of activations for a component whose weights are 822 MB** - 944 GB for one component against a 93 GB rack - and refused the model before it ran, advising the operator to obtain more host RAM. The estimator was not wrong. It was reading a corrupted annotation that had been certified as sound.
* **why it was read as an estimator defect for a day** because the number is absurd and the estimator is where absurd numbers come out. The discriminator was to profile the graph at its OWN build-time binding, where the peak is 40–55 MB: the estimator reproduces the build-time shapes exactly, so the fault is upstream of it. **An instrument that reproduces its calibration is not the thing that is broken.**
* **the discriminator that must replace consistency** plausibility, not self-consistency - a dim resolving to 129 036 for an ordinary request, an H resolving to the value of another axis, a W resolving to a product. None of these is detectable by asking an expression to agree with itself.
* **the census - RETRACTED, then redone: an accident, not a family.** The first census resolved shapes with `InputConfig.to_symbol_map()` and reported 22 components across 12 containers - every video container in the zoo. **That census was wrong, and wrong because of the instrument.** `to_symbol_map()` is a POSITIONAL map: it binds `s0`→batch, `s1`→latent_h, `s2`→latent_w by position. These containers DECLARE their symbols (`s1: time`, `s2: height`, `s3: width`, in `symbolic_context`), and the profiler's real entry point, `build_symbol_map()`, applies those names over the positional base. Prism uses the named one. I used the positional one, bound `time` to a spatial extent, and read the consequences as corruption.
* **what the correct map says** redone with `build_symbol_map` across the same 182 graphs at the same three bindings: **3 components, 2 containers.** And two of those three are a false positive of my own threshold - `Wan2.2-I2V/transformer` and `transformer_2` carry `dim1 = mul[time, height, width]`, 150 at build time = 5×10×12, which is **exactly right**: a DiT flattens the latent volume into a sequence. They cross a >100×-of-build-time-value threshold only because the build stimulus is FRUGAL (latent 10×12) against a 512² request - the very trap named two entries below, unapplied to my own census. Their peak estimate is 2 104 MB, entirely sane.
* **what actually remains: one container, one component, one dimension.** `CogVideoX-5b-I2V/vae_encoder`, `aten.cat::6`, `dim2 = add[s1]` with `s1` declared `time` at build-time value 1: it is **3** at build time and resolves to **8 751** when `time` binds to 5. No causal padding does that. Everything else in the zoo resolves as it did at build time - `Wan2.1-VACE/vae_encoder` resolves `[1, 192, 1, 56, 88]` to itself, exactly.
* **and the H/W half of this entry was also my artefact** "H resolves to the value of W, W resolves to their product" was the positional map binding spatial symbols to the wrong axes. Under the declared map, H resolves to 112 and W to 176 - their build-time values. **What survives is the temporal dimension alone.** The 944 GB refusal stands: Prism computed it with the CORRECT map, which is why its number was right while mine were noise.
* **the lesson, and it is the day's own** the one measurement made from the start with the right instrument - a peak estimate exceeding the whole rack, 1 component of 182 - was right all along and never moved. Four further instruments built on top of `to_symbol_map()` produced four confident, wrong answers. **A map named `to_symbol_map` on a class named `InputConfig` looks like the symbol map; it is the positional base the real one is built from.** Two functions, one obvious name, and the obvious one is the wrong one for this question.
* **is the missing `latent_height` the SAME fault? No, and the data says so** the two looked like one container-builder defect on one family - one losing an annotation, the other corrupting it. They are different recording steps. The containers that fail on `latent_height` have an **empty topology summary** (`components.<n>.shapes: EMPTY` on Allegro-TI2V, Open-Sora-v2, Wan2.2-I2V) while their GRAPHS carry the latent input perfectly well (Allegro-TI2V declares `[1, 12, 5, 14, 22]`, Wan2.2 `[1, 36, 5, 10, 12]`). And the corruption counts do not track the loss: the three that lose the summary score 2175, 912 and 369, the eight that keep it score 121 to 1543. **B is an unpopulated summary; C is a mis-named symbol.** Two fixes, not one.
* **what the runtime can and cannot do about C** four structural invariants were tested against the corrupted annotations and ALL FOUR are satisfied by them: each expression reproduces its own build-time dim; each symbol carries exactly one build-time value per graph (182 of 182); every shape-preserving op resolves exactly as its input does (0 violations in 182 graphs); a convolution's output channel against `weight.shape[0]` is defeated by gated convolutions, whose weight legitimately carries twice the output channels. The runtime has **no independent source for what axis a dimension describes** - the graph's only statement about that IS the annotation under test - so the identity check cannot be built here. It belongs where the container builder holds the module and the real tensor.
* **and the capability that blocks the runtime's fallback** the one check the runtime COULD make is on its own conclusion: a peak that grows far more than the request's own input does. That needs the container's **build-time binding** as an anchor, and there is no way to ask for one: `estimate_peak_memory(input_config=None)` does NOT profile at the build-time binding - it silently falls back to `InputConfig()`'s defaults, a 1024x1024 batch-2 request. Every threshold measured against that anchor is measured against a second request. **Named as the missing capability - a build-time-binding profile - rather than worked around**; a gate whose threshold was calibrated on a false anchor was built, measured, and reverted rather than shipped.
* **where the fix is born** at build time, not here. A channel count is a weight property and must never carry a symbol; a temporal axis must not be expressed over a spatial one. Compensating in the estimator would make the runtime paper over a build-side limit, which this engine does not do.

---

### 27 - a gate that never passed was never tested

* **date** 2026-09-12 · **machine** Dell · **site** my own invocation of `tools/r33_sys_modules_probe.py`
* **what it reported** `torch in sys.modules at exit: False`, and `0 torch modules loaded`, for **both** Orpheus builds - including the one whose successful run had just been observed importing `site-packages/snac/snac.py` and reaching the HF Hub mid-request. A clean green over a claim that was false.
* **what it actually measured** nothing. Its own preceding line reads `the run exited 2` - an argparse error from the way I passed the arguments. The run never reached the decode path where the vendor package is imported, so `sys.modules` at exit is a statement about a process that did nothing. **The probe exited 0 while reporting on a run that exited 2**, which is why the green looked like an answer.
* **the form, and it is the cousin of entry 24** entry 24 was *recording a condition is not checking it*; this is *a green from a run that did not happen is not a result*. Both produce an artefact that reassures. Together they explain why four prepared campaign scripts were found this same day with no clock door while everyone believed them guarded: an instrument that emits something is read as an instrument that checked something.
* **why it did not cost anything this time** only because the direct evidence existed independently - the plain build's own run log, from the run that produced its WAV, carries `Warning: You are sending unauthenticated requests to the HF Hub` and the `snac` frame. Had the probe been the only instrument, it would have certified the opposite of the truth, and the R34 violation would have been recorded as absent.
* **closed by** not citing it. The verdict in `validation_outputs/orpheus_slug_decision_20260912/VERDICT.md` names the probe run void, says why, and rests the conclusion on the direct log evidence. **The repair the probe needs is its own: a probe must refuse to report on a run that did not exit 0**, rather than describing the `sys.modules` of a process that died at argument parsing. Named here; not yet written.
* **the rule it re-earns** feed a known-good input and see the instrument PASS before trusting any of its failures - and equally, see it FAIL on a known-bad one before trusting any of its passes. This probe had never been watched doing either in this session.

---

### 28 - a refutation made with a broken instrument is not a refutation

* **date** 2026-09-12 · **machine** Dell · **site** `InputConfig.to_symbol_map`, and four instruments built on it in one day
* **what happened** the owner prescribed an identity check on symbolic dimensions - verify that the symbol a dimension names belongs to the axis it claims to describe. I answered that it **cannot be built in the runtime**, and I answered it with a measurement: four exact structural invariants, all four satisfied by the corrupted annotations, and the conclusion that *the runtime has no independent source for what axis a dimension describes - the graph's only statement about that IS the annotation under test.* The owner accepted it. **It was false.** Every graph carries `symbolic_context.symbols` with `{name, trace_value, source}` per symbol - `s1: {"name": "time", "source": "input::args::dim_2"}` - and the container builder has written it from the beginning. The independent source exists and is complete.
* **why the measurement did not show it** because it was taken through `InputConfig.to_symbol_map()`, the POSITIONAL base (`s0` batch, `s1` latent height, `s2` latent width). Bound that way, a video container's `time` axis takes a spatial extent, the resolved shapes explode, and the explosion reads as corruption. The same instrument produced a census of "22 components across 12 containers, every video container in the zoo"; redone through `build_symbol_map`, which lays the declared names over that base, the true count is **one container, one component, one dimension**.
* **why this is worse than an ordinary wrong answer, and is its own entry** a false ASSERTION invites checking. A false REFUTATION closes the question: it says *there is nothing here*, and nobody looks again. This one closed a line of work that was correct, and it closed it with the authority of a measurement - four invariants, exact, reproducible, and all of them measured through the same broken lens. **The cost of a refutation is the enquiry it ends, and that cost is paid silently.**
* **the signal that was there and was not read** one number never moved. Prism's own estimate - 944 GB for the offending component - was computed with the CORRECT map from the first minute and stayed put across every instrument I built, while all of mine moved. **A measurement that holds still while yours move is not agreement; it is the control.** Neither of us read it as one.
* **and the knowledge was already in the file** `build_symbol_map`'s docstring documents the 2026-08-10 root case in full: Qwen3-Omni's mel-frame axis, named `seq_len`, bound to the global text config instead of the 441 frames seen at build time, the estimate collapsing, `block_scatter` packing a 16 GB card to 15.77 GiB with no headroom. It is written at the exact place it needed to be read - **inside the function that was not called.** A note cannot reach the caller who calls the other one, and this same note had already failed once.
* **closed by a refusal, not a note** `to_symbol_map` now RAISES, naming what it used to return and both ways forward; the positional base survives as `positional_symbol_map`, whose name carries its own hypothesis; `build_symbol_map` is the single caller. Measured first: the whole repository contained **exactly one** call site, `build_symbol_map` itself - every other caller was a throwaway script of mine, which is precisely the population a rename would not have reached and a refusal does.
* **seen failing** restoring the old behaviour (`to_symbol_map` returning the base again) turns the refusal test red; the declared-vs-positional test shows the two maps a factor of 12 apart on the same axis of the same graph.
* **the rule** a census is not a result until its instrument has been confronted with a measurement taken another way. And a refutation is an assertion with a longer shadow: it deserves MORE corroboration than the claim it kills, not less.

---

### 29 - a rule checked only at the build-time point is blind to every error that cancels there

* **date** 2026-09-12 · **machine** Dell · **site** the container builder's symbolic rules, the `cat` and convolution rules; visible in `CogVideoX-5b-I2V/vae_encoder`
* **the general form, and it is why none of our gates could catch it** a symbolic rule is validated by ONE comparison: does the expression it produces reproduce the extent witnessed at build time? That comparison is made at a single point of the symbol's domain - the build-time value. **Any error that happens to vanish at that point is invisible to it, permanently, by construction.** Not because the check is weak, but because a check at one point cannot separate two functions that agree at that point.
* **the instance** the causal temporal pad concatenates three slices of the SAME tensor to turn 1 frame into 3. The rule sums its inputs' symbolic dims - correct in general - and records `3·s1`. **The truth is `s1 + 2`**: two of the three inputs are fixed-size padding, not independent extents. At build time `s1 = 1`, and `3·1 = 1+2 = 3`. The two functions agree at exactly one point of the domain, and that is the only point anyone looks at.
* **what turned an error into a catastrophe** the causal convolution that follows brings the concrete extent back to 1 while KEEPING the 3-reference expression - its temporal reduction is never applied, so the error does not settle. Each of the seven resnet blocks triples it again: `3 → 9 → 27 → 81 → 243 → 729 → 2 187`. The recorded function is `f(t) = 2187·t − 2184`, and `f(1) = 3` still. **A factor-3 error compounds to a factor-2187 one while remaining exactly correct at the point of validation.**
* **what it cost** Prism evaluates it faithfully and asks for **944 GB of activations for a component whose weights are 822 MB**, refuses the model, and advises the operator to obtain more host RAM. Every downstream instrument inherited the absurdity and none could contradict it, because the annotation passes the only test there is.
* **why no gate of ours could have caught it** the shape resolver's TRUST GATE (register 26) asks precisely this question and nothing else: does the expression reproduce its build-time dim? It does. The symbol-consistency check passes (one build-time value per symbol, 182 graphs of 182). The shape-preserving-op check passes (0 violations in 182 graphs). **Four independent structural invariants, all satisfied, all evaluated at the same single point.**
* **the remedy, in form** a rule must be checked at a point where the error CANNOT cancel - which for a symbolic rule means **at least one binding other than the build-time one**. A test whose stimulus has `s = 1` will be green for the very reason that blinded the gate. Where a second binding is not available, the rule's structure must be asserted directly (a causal pad is `s + k` and the `k` is a literal), not inferred from an agreement of values.
* **and the corollary for tests** this generalises the shape rule already in `what-a-green-test-proves.md` - *a test proves nothing at a shape that makes all its branches equivalent*. Here it is sharper: **`1` is the value at which multiplication and addition stop being distinguishable**, and a frugal build stimulus tends to produce exactly that value on the axis being symbolized. The most economical stimulus is the one that hides the most rules.
* **the census - a population, and a small one** the question the instance raises is not *is this container broken* but *where else could a defect of this class not be seen*. `tools/symbol_collision_census.py` asks it of every declared symbol in the catalogue: 182 component graphs, every axis, its build-time value, and whether that value is one at which distinct rules agree. **25 components of 182, in 20 containers of 56.**
  * **5 arithmetic collisions**, all at build-time value 1 - the worst value, where `k*s`, `s+(k-1)`, `s**n` and `s` are one rule. **One of the five is the defect above.** The other four are `Allegro-TI2V/transformer` (`seq_len` from an attention mask), `Janus-Pro-7B/gen_embed`, `Qwen3-Omni/talker.code_predictor…codec_embedding` and `openaudio-s1-mini/codec.decoder`, all `seq_len`. None is known to be defective; none can be CLEARED by the build-time-point check either.
  * **34 weight-extent collisions** - an axis whose build-time value equals a parameter extent of its own component, so a dim bound to the wrong quantity reproduces the build-time value anyway (`real-esrgan` height and width at 64; `parakeet/joint` seq_len at 1024).
  * **the batch axis is excluded and counted, never dropped.** It is 58 of the 293 raw flags and nearly all of the 57 at build-time value 2, and it is a DELIBERATE requirement at those values - a batch symbol is never a literal 1, and 2 is the CFG batch. Listing it buries the rest; `--all` shows it for anyone re-examining the decision rather than its consequences.
* **filed** `D-CAUSAL-PAD-SYMBOL-COMPOUNDS` in `DETTE.md`, with the blast radius measured (2 187 references for the offender, 5 for the next across every 5-D component of 56 containers) and the remedy named as a container-builder workstream requiring a rebuild of one container.

---

### 30 - an artefact of the right size is not a success

* **date** 2026-09-12 · **machine** Dell · **site** my own reading of the Allegro-TI2V rebuild chain
* **what happened** the chain built the container, verified the corrected topology inside it, and then **the container builder's `replace` command was refused by argparse in under a second** for a missing positional argument. I looked at `models/video/Allegro-TI2V/model.nbx.building`, saw 26.1 GB - the right size, the right name, the right minute - concluded "it is at the rename", and reported the chain as in flight. It had already failed. **The flight recorder held the word `failed` the whole time and I never read it.**
* **the cost** two hours in which the queue was believed to be advancing and was not. The owner found it from OUTSIDE, by querying the hub and seeing a date of 6 September against a local artefact of 14:06 - which is a good catch and also the wrong place to have to catch it from.
* **the form** a file of the expected size is evidence that a process WROTE, not that it SUCCEEDED. Size, name and timestamp are all downstream of the work; the exit code is the only witness that reports on the whole of it. **The witness that adjudicates is the exit code, never what is left on disk.**
* **its cousin, and the reason this is a form and not an anecdote** the other machine wrote the same shape from the other end: a 10 MB PNG whose file size, dimensions and name were all correct, and 99.7 % of whose pixels were 0 or 255. A plausible artefact is the most expensive kind of silence, because it satisfies every cheap check.
* **why the instrument was already there** `tools/flightrec.py` exists precisely to make an interrupted job legible, writes `failed` into a record before anything else, and the session hook prints it. It was armed, it was correct, and it was not consulted. **Having the instrument and looking elsewhere is a distinct failure from not having it**, and the remedy is not another instrument.
* **closed by** the rule, not a tool: a chained step reports on the STEP'S exit status, and a chain that ends anywhere but its last line is reported as failed until its exit code says otherwise. On this machine the exit code is one command away at every point - `flightrec status`, the `|| { echo FAILED; exit 1; }` the chain already carries, and the record itself.
* **the third of a family in one day** a snapshot path read from a truncated usage line, backticks executed inside an unquoted heredoc, and a positional argument never seen because the same `grep` filtered it out. All three are *a composition I did not re-read*, and all three were caught by something refusing correctly - argparse twice, the builder once (*"a component with no weights is a build failure, never a container to ship"*). The refusals worked. The reading did not.
* **five in one day, and the fifth names the remedy.** After the four below came a
  request built by `request_args` - the single source of truth - then **joined into a
  shell string and re-split on spaces**, so the multi-word prompt became separate
  arguments and argparse refused: `unrecognized arguments: red apple rolling slowly
  across a wooden table`. **A list of arguments passed through a shell string stops
  being a list.**

  All five are one class: *a composition whose quoting I did not think through*. A
  truncated usage line; backticks expanded in an unquoted heredoc; a positional
  filtered out by my own grep; a `-m` message the shell read as code; an argument
  list flattened to a string. **The remedy is not better quoting - four of the five
  happened AFTER I had diagnosed the mechanism and written down the fix.** It is to
  stop generating shell from nested heredocs at all: the launcher is written in
  Python, where an argument list stays a list and `subprocess` takes it without a
  shell. A rule you must remember at every call site is a rule you will not apply;
  a shape that has no quoting to get wrong needs no remembering.

  And the whole family was caught by something refusing correctly - argparse three
  times, the builder once (*"a component with no weights is a build failure, never a
  container to ship"*), bash once. **The refusals worked every time. The reading
  did not.**
* **and the fourth arrived while this entry was being committed**, which is the most useful thing in it. The commit carrying this text used `git commit -m "…"` with DOUBLE quotes, so the shell expanded the backticks and parentheses inside the message body - `command not found`, `syntax error near unexpected token '('`, and git then read fragments of the prose as pathspecs. **I had already diagnosed this exact mechanism earlier the same day and written that the fix was `<<'MSG'` with quotes, and then did not use it.** Knowing a rule and applying it are different acts, and the gap between them is not closed by knowing the rule harder. **A commit message is a file, and it goes in through a quoted heredoc - never through an argument the shell reads.**

---

### 31 - two decisions, each correct alone, wrong together

* **date** 2026-09-12 · **machine** Dell · **site** the container builder's worker, two branches ~800 lines apart
* **the form, and it is the hardest of this register to prevent** every other entry has something to correct: a check that checks nothing, a name that lies, a green over a run that did not happen. **Here both decisions are right.** There is no one to correct and no line to call wrong - only a COMBINATION to forbid, and nothing in the code says the two are related.
* **decision one, and it is load-bearing** the single-frame I2V encoder is built at `T=1`, deliberately, with its reason stated where it is done, in substance: the vendor's causal frame-chunk loop unrolls per build chunk (3 chunks at T=9 broke replay at T=1); built at T=1 it is the T=1 runtime, a single chunk, exact. Raising it breaks replay. The comment even ends *"H/W stay symbolic"* - its author did not expect T to be.
* **decision two, and it is reasonable** a pixel-space video input `[B, 3, T, H, W]` gets an explicit per-dim role declaration, because, in substance, the naming convention has no rule for the positional 'args' input, so T/H/W froze at the build-time values. Declaring the layout is exactly right; it was added to FIX a freezing defect.
* **what they do together** a **constant axis receives a symbol, at the value where every rule agrees.** `k*s == s+(k-1) == s**n == s` at 1, so the causal pad's `s + 2` was recorded as `3*s`; seven resnet blocks compounded it to `2187*s - 2184`, still exactly 3 at the only point the build-time check looks at; and the engine asked for **944 GB of activations for a component whose weights are 822 MB**.
* **why no review catches it** the two branches are eight hundred lines apart, each carries a correct justification, and neither mentions the other. A reviewer reading either one agrees with it. There is no diff in which they appear together, and the defect exists only in their conjunction.
* **closed by** naming the conjunction where one of the halves already stands: the role declaration now asks whether the axis is constant, and gives it a role OUTSIDE the symbolizing set when it is. Measured on the live container, `2187 -> 1` references and `aten.cat::6` returning to the `literal 3` it always was, with `batch`/`height`/`width` keeping their own names.
* **and the near-miss that is worth as much** the first attempt used `dynamic_dims_spec`, which symbolizes the chosen dims - and, **by its own documented contract, renames every one of them `seq_len`** ("a variable SEQUENCE axis"). All three surviving symbols came back as `seq_len`, and since the engine's `build_symbol_map` binds BY NAME, a height would have bound to a sequence length at runtime. **A worse defect than the one being fixed, shipped as its fix.** It was caught by re-reading the differential's own numbers instead of its verdict line - the discipline that failed seven other times the same day and held here.
* **the rule** when a value is chosen for one reason and interpreted for another, the two places must name each other. A justification that is complete in itself is exactly the one that will not mention the constraint living elsewhere.

---

## The Mac's entries

Entries 13 and 14 are the Mac's, transcribed from `bb68493` because they are
part of the count and the count had to be one list. **The Mac completes its own**
: any instance found there that is not above should be appended here with the
same fields, and any `?` in 13 or 14 corrected in place by the machine that has
the evidence.

The rule for both machines is the same: append, never renumber, and write `?`
rather than a plausible reconstruction.

## What the count is worth

132 entries, 125 in the rack's block (1-499) and 7 in the Mac's (500-999) - numbers are allocated per machine since 2026-09-22, when the same number was appended twice in one day for two different defects - of which five are placeholders and 124 carry a site. Two
machines, two weeks of concentrated looking. Almost every one produced silence
or a green rather than an error - and two do the opposite, which is why they are
here rather than elsewhere: **65** (a door that held a COPY of its authority's
format list and refused every upscaler) and **67** (a gate whose classifier
assumed both graphs shared a stimulus, so it scored a correct repair FAIL and
could not see the transition it is named for). A false refusal costs what a
false pass costs - a card idle, a repair postponed - and its cause is the same:
an instrument whose model of the world excludes the case in front of it.

**"Not one was found by a test" was true until 2026-09-12 and is no longer.**
They are still overwhelmingly found by users, by contradictions between two
numbers, by reading generated code, and by another instrument built for
something else - entry 40 was a component-by-component size comparison run by
hand because 17.32 GB did not match the 21.6 GB a listing showed. But entry 38
was found by its own instrument's output table, where the one case with a fitted
slope sat BELOW seven the predicate had invented, and the sentence you are
reading was corrected because the test that counts this register caught the nine
entries added without updating it. A test can find one of these. It has to be a
test of the thing's OWN consistency - a count against its entries, a proven case
against its ranking - rather than a test of the code the instrument watches.

That is the argument for the register: a class this large, whose members are
invisible to the suite by definition, is only tractable if its instances are
written down where the next person will look.

### 32 - a door placed at two of the three save sites, on a path the work does not take

The container builder's graph step on `--component vae_encoder` exited 0 and printed `Saved: ... (3305 ops)`
on a graph the depth-collision door refuses when run against the same file by
hand. The door had been wired at the two `graph.json` save sites found by
grepping for the R19 prune call in the container builder's orchestrator. The video build
takes neither of them: it runs in the worker SUBPROCESS and saves in
the worker's own module, the third site.

The container builder's dead-subgraph pass says **"the three graph.json save sites"** in
its own docstring, as placement guidance for exactly this kind of pass. That
docstring was read while placing the door, quoted in the commit that placed it,
and two sites were wired.

What makes it this class and not an ordinary miss: the build **passed**. A gate
at a call site the work does not take is green for the reason that blinds it, and
its green was read as "25 clears the graph" for the twenty minutes before the
file was checked by hand.

Seen failing: with the third site wired, the same command refuses and names the
symbol, its build-time value and the candidate.

**The rule that generalises**: when a pass must run at every exit of a stage,
count the exits from the code, not from the search that found the first ones -
and a docstring that names the number is an assertion to CHECK, not a note to
nod at.

### 33 - a flag accepted upstream, dropped downstream by `parse_known_args`

The time-stimulus flag, at 33, was declared on the container builder's graph command, declared on its worker, and
propagated into the worker command line by the orchestrator. `run_worker()`
re-parses `sys.argv` with its own parser and ends with `parse_known_args()`, so
the option was discarded without a word and the worker built at its seed of 25.

The failure did not look like a dropped flag. The door then recommended 33 on
every iteration, and the fixed-point driver reported eight steps of `25 -> 33 ->
33 -> 33 ...`. Read as data it says "this axis does not converge"; the truth was
"this axis was never moved". Two minutes of GPU and a wrong conclusion about the
model.

**The rule**: `parse_known_args` converts an unknown option into silence. Any
option that crosses a process boundary is declared on BOTH sides or it does not
exist - and an option accepted at the top and discarded at the bottom is a silent
bypass wearing the name of a decision, which is precisely what
`docs/reference/proving-by-doors.md` forbids when it says the opening must be
named and never silent.

### 34 - a census that re-counted the class it had excluded four hours earlier

`tools/symbol_collision_census.py` excludes the batch axis by NAME, with a
comment explaining that a batch symbol at 1 is a deliberate project decision and
that listing it buries the actionable axes - of 293 flagged axes it was 58.

`tools/depth_collision_census.py`, written the same day to supersede it at depth,
did not carry the exclusion. It reported **117,426 dims at extent 1** and a list
of "surprises" headed by LLM and audio components. Every one of them was a batch
axis at 1 on every tensor of a large graph. The instrument's own predecessor
contained the fix, in a comment written to prevent this exact reading.

It also produced a false negative in the other direction: attributing to `time`
every dim owned by another symbol turned a residue into a claimed "172-deep
structural plateau, no stimulus escapes them", which was written into
the container builder's worker as the justification for a stimulus value. With the
three-way split (this symbol / another symbol / no symbol at all) the structural
count across all 182 local graphs is **zero**.

**The rule**: a deliberate exclusion is part of the measurement's definition, not
a detail of one implementation. When an instrument is superseded, the exclusions
are the first thing ported and the first thing tested - otherwise the successor
is a regression wearing a larger number.

`tools/depth_collision_census.py` was WITHDRAWN rather than repaired: repairing it
would have produced a second copy of `tools/stimulus_from_depth.py`, which does
the same reading with the three-way split and answers with an actionable value
per symbol instead of a total. It never reached a commit that claimed its
numbers; the numbers it produced are recorded here so the retraction outlives the
file.

### 35 - an instrument that answered with a number obtained by the extrapolation it exists to distrust

The depth-collision door refuses a graph and names "rebuild with `time` at 25".
That value is computed by evaluating the graph's recorded expressions at a point
OTHER than the one that produced them - which is the exact operation the door
exists because nobody can trust.

Where it is simply invalid: when the model's program unrolls a loop whose trip
count depends on the symbol. The Wan VAE encoder emits 1448 ops at T=9, 2271 at
17, 3305 at 25, ~100-130 ops per frame, and every module group is exactly linear
in the chunk count `(T-1)//4+1` - 3 chunks to 5 chunks moves the four groups
8 -> 14, 21 -> 35, 6 -> 10, 3 -> 5, fitting `3k-1, 7k, 2k, k`. Each rebuild
re-unrolls, and the blind count stayed at **135 through T=17, 25, 33 and 41**
while the recommendation walked 25 -> 33 -> 41.

The refusal was right every time. The number beside it was an invitation to keep
paying for builds.

**The remedy shipped**: the value is now printed as a CANDIDATE that says what it
is, the authority is the loop that rebuilds
(`nbx/campaigns/prepared/stimulus_fixed_point.py`), and a blind count that does
not FALL between two iterations is reported as a plateau - measured, not assumed.

**The rule**: an instrument may refuse without knowing the remedy. When it offers
one, the offer carries the same burden of proof as the refusal, and "I evaluated
my model outside the range where it was fitted" does not meet it.

### 36 - the statistic, across eight instruments in one day

Of the eight instruments that carried a claim on 2026-09-12, **every one that was
seen saying NO told the truth; the ones never seen refusing did not.**

Seen refusing, and correct:
1. the clock door - named the two diverging cards before any campaign started
2. the timeout refusal - refused a run whose own recorded cost exceeded its clock
3. the flight-recorder refusal - refused an unrecorded long GPU run
4. `to_symbol_map`'s refusal - the one call site it had was the right one
5. the artefact witness - refused the stale cached graph on its first production run

Never seen refusing, and wrong:
6. the depth-collision door at two of three save sites (entry 32) - passed a graph
   it refuses by hand
7. the differential script that printed `before max 2187, after max 1` and
   concluded NO CHANGE - it diffed by common tid across a 389 -> 265 op rewrite
8. the build-progress reading - a `model.nbx.building` at 26.1 GB reported as a
   chain in flight while the recorder said `failed` (entry 30)

The asymmetry is not luck and it is not about care. An instrument is exercised by
the act of refusing: you cannot watch it say no without learning what it read. An
instrument that only ever agrees is never exercised at all, and its agreement is
the same shape whether it is correct or absent.

**Operational consequence**: the cost of a gate is not its code, it is the
injection that turns it red. Landing a gate without one buys a green whose
provenance is unknown - and the register now has thirty-six entries saying what
that costs.

## The executable form of entry 30's rule

Entry 30 ended in a sentence: *a verification names the artefact it read, and
refuses if that artefact predates the change it verifies.* A sentence in a
register is read by whoever is already suspicious, and both instances of entry 30
happened to someone who was not.

`tools/artefact_witness.py` is that sentence as a refusal:

```python
from artefact_witness import witness, StaleArtefact
w = witness(cached_graph, ("git", builder_repo, depth_gate_path))
print(w.line)   # names path, size, sha12, write time, and the reference commit
```

It prints the artefact's identity whether it passes or fails, and raises
`StaleArtefact` when the file is older than the commit that made the change. Seen
both ways before it was trusted: it passed the rebuilt Wan encoder written at
15:05:51 against a commit at 14:48:40, refused the CogVideoX encoder written on
2026-06-25 against the same commit, and then refused a stale cached graph on its
first production run inside the class-E chain - which is the only reason that run
did not report on a state the change had never reached.

The reference may be a commit (`("git", repo, pathspec)`), another artefact
(`("file", path)`), or a raw timestamp with a label. A witness with no reference
point is refused at the CLI: that is a timestamp, not a verification.

**What its conservatism costs, measured the same day.** The rule dates a change by
the last commit touching the referenced file, so an UNRELATED edit to that file
makes every earlier artefact stale. It happened within the hour: a commit that
only extended a CLI flag's reach touched the container builder's worker, and the witness then
refused a graph built twenty-four minutes earlier. The graph was rebuilt - and
came back with the SAME sha, `7216b9fb1478`, bit for bit.

That is the right trade and the reason is R27/R28: because builds are
bit-reproducible, a false alarm costs sixteen seconds and returns a proof that the
change was inert. A rule that refused to refuse until it could tell relevant edits
from irrelevant ones would need to model what every change touches, which is the
reasoning it exists to replace. **A conservative refusal whose false positives are
cheap to clear is better than a precise one that has to be right.**

### 37 - a build that packaged a video model without its backbone, and said COMPLETE

The container builder's `build` command produced a 5.45 GB CogVideoX-5b-I2V container against a 21.6 GB
hub artifact and exited 0. The snapshot's `transformer/` held `config.json` and a
103 KB weights index and nothing else - its 11 GB had been purged on 2026-09-07
under R38 - so the backbone was copied as a generic MODULE rather than a
component.

Everything the build printed was true. `BUILD COMPLETE`, `Graphs: 3/2 copied from
cache`, and a container write audit that listed every removed transformer shard
by name. The one line that carried the verdict read `Components: vae,
text_encoder`, in the middle of a successful-looking summary, and the chain that
called it checked `NBX.exists()` - an existence test, which is the weaker half of
entry 30's lesson applied to an artefact of the wrong size instead of the right
one.

The upload of that container onto the working hub slug had already started. It
was caught by comparing 6.3 GB against the 21.6 GB the hub listing showed - by
eye, which is not a gate. Nothing was lost on the hub: `replace` uploads to a
distinct key and repoints only after checksum verification, and the upload was
stopped at 0% of 6.73 GB. The complete LOCAL container was lost, because
`--overwrite` had already replaced it before anything could object.

**Two placements, and only one of them is a door.** The first version of the
refusal ran after the build and reported over the wreckage. It now runs at entry,
on the snapshot, before the builder is called.

**The predicate is the cause, not the symptom.** Comparing the topology's
declared components against the manifest flagged `vae_encoder`, a registry alias
built from `vae`'s weights and deliberately absent from the manifest of every
healthy video container. A door that fires on a correct build is uninstalled
within the week. The shipped test is: a directory holding a `*.index.json` and no
weight file declares weights it does not have.

**The rule**: when a build degrades a component instead of failing on it, the
degradation is the defect. A pipeline stage may not silently change WHAT it is
producing - and the summary line that records the change is not a warning, it is
an artefact-integrity claim that nothing checked.

### 38 - a census predicate that was a tautology at the value it was applied at

Asked how many catalogue components unroll a temporal loop, the first instrument
scored each graph by how many of its module groups repeat a number of times `r`
explained by the chunk count `k`: `r % k == 0 or r % k == k-1`. It reported
**seven components at a perfect 1.00** across five containers.

Every one of them had `k = 2`. At `k = 2` the predicate reads
`r % 2 in {0, 1}` - **every integer passes**. The score was 1.00 by construction
and said nothing about those graphs.

The tell was in the same table and was legible before the verdict: the ONE
component with two build points and a fitted slope - `Wan2.1-VACE/vae_encoder`,
517 ops per chunk, the case the whole question came from - scored **0.79 and fell
below the threshold**. An instrument that ranks the proven case beneath seven it
invented is not mis-tuned, it is measuring something else.

Read on the two fitted points, the real signature is far sharper and needs both
of them: between k=5 and k=7 the twelve module groups move as `27k-40`, `19k-26`,
`16k-17`, `13k`, `13k-12`, `7k`, `4k`, `3k-1`, `2k`, `2k-2`, `k`, and one
constant. **Eleven of twelve affine in k.** A divisibility test on one graph
passes `2/k` of integers by chance and cannot separate "r copies because k
chunks" from "r copies because the architecture has r of them".

**The rule**: state the null before the score. A predicate that accepts a known
fraction of random inputs must be reported against that fraction, and one whose
null reaches 1.0 at the values actually present in the data has no power there
and must REFUSE rather than return a number. The replacement measures two build
points from the same container builder and fits the slope; its positive and negative
controls sit on the same model - encoder 517 ops per chunk, decoder flat at 384.

### 39 - a heterogeneous rack, and a card chosen without reading its size

Twice within ten minutes, on a rig whose four cards are two 16 GB V100s and two
32 GB V100s:

* `Allegro-TI2V` was run pinned to `CUDA_VISIBLE_DEVICES=0` and died at
  `aten.convolution::0` asking 9 GB with 11.4 GB already live. Card 0 is a 16 GB
  card and the container is 19 GB.
* The unroll measurement campaign was pinned to card 1 - the other 16 GB card -
  and reported `no graph` on build after build. On card 3 the same command
  succeeded in fifteen seconds.

Neither is a memory bug and neither says anything about the artefacts under test.
Both were about to be written down as one: the first as "the re-uploaded Allegro
container does not run", the second as "these components cannot be built".

**And the pinning itself was the error, not just the choice of card.** Prism's
job is placement across the rack; `CUDA_VISIBLE_DEVICES=0` removes the rack and
then reports that the model does not fit. The retry on `"2,3"` was worse - it
remapped the ordinals and produced a sticky `cudaErrorIllegalAddress`, which is
the class the memory already records: anything resolving a real device index
fails under pinning, so an unpinned run comes BEFORE calling a failure a
regression.

**The rule**: on a heterogeneous rack, a card index is not a resource. Read
`memory.total` per card before choosing, and prefer no pinning at all so the
placement engine sees what it was written to see. A failure from a pinned run is
a fact about the pinning until an unpinned run says otherwise.

### 40 - a door that caught the extreme case and passed the partial one

The starved-snapshot door landed the same morning (entry 37) tested a component
directory for "an index and NO weight file at all". `CogVideoX-5b-I2V`'s text
encoder holds `model-00001-of-00002.safetensors` and not
`model-00002-of-00002.safetensors` - both casualties of the same 2026-09-07
purge that took the transformer. The directory has a weight file. The door passed
it.

The build then wrote a 17.32 GB container carrying **half a text encoder**,
reported `BUILD COMPLETE`, and its upload onto the working hub slug ran for five
minutes.

What caught it was not a gate. It was a component-by-component size comparison
against the installed container, run by hand because 17.32 GB did not match the
21.6 GB the hub listing showed:

| component | installed | new archive | delta |
|---|---:|---:|---:|
| text_encoder | 8.87 GB | 4.66 GB | **−4.22 GB** |
| transformer | 11.05 GB | 11.05 GB | 0 |
| vae | 0.81 GB | 0.81 GB | 0 |

A halving in exactly one component, with the others byte-identical, is a missing
shard and not a dtype change - and the shard count was one `index.json` away.

**The sharper predicate needed no new information.** The index NAMES its shards.
It now reads `weight_map` and refuses on any declared file that is absent,
naming it: *"text_encoder/ model.safetensors.index.json -> 1 of 2 shard(s)
absent: model-00002-of-00002.safetensors"*.

**The rule, and it is the second time today**: a predicate written for the case
that motivated it will catch that case. Ask what the ALMOST-right input looks
like - the directory with some of its weights, the container with most of its
components, the graph with one axis still blind - because that is the input that
gets past and the one that is expensive. The extreme case announces itself; the
partial case is indistinguishable from success until something compares it
against what it should have been.

**And the comparison that caught it belongs in the tool, not in a person.** The
previous artefact - the installed container, the hub's size, the last build - is
a declaration of what this thing should contain, and every one of those three was
available to the code that wrote the container.

### 41 - `ast.parse` said "parse ok" on a file Python refuses to run

A timeout was added to two hub requests in the container builder's entry script. Both calls already
carried a `timeout=10` further down, past the end of the six-line window the edit
had been read in, so the result was a duplicate keyword argument.

The check run before landing it was:

```python
python -c "import ast; ast.parse(open('<the entry script>').read()); print('parse ok')"
```

It printed **parse ok**. Duplicate keyword arguments are rejected when the AST is
COMPILED, not when it is parsed - `ast.parse` builds the tree and stops, and the
duplicate-name check lives in the symbol table pass that `compile()` runs after
it. So the instrument answered a narrower question than the one it was asked, and
its answer was true.

The entry script was unrunnable for twelve minutes. The Open-Sora conversion chain
started in that window, called the container builder's `build` command, and reported a `SyntaxError` in its
own log - where it reads as a build failure of the model rather than as a broken
tool.

**The rule**: a syntax check is `compile(source, name, "exec")`, never
`ast.parse`. More generally - when an instrument and the thing it stands for are
two different phases of the same pipeline, the instrument is only as good as the
phase it runs. Asking "does this parse" and reading it as "will this run" is the
same substitution as asking "is this file the right size" and reading it as "is
this file complete" (entry 30), and it fails for the same reason: the cheap
question was answered honestly.

Second observation, recorded because it recurred twice in an hour: **both defects
came from an edit window too small to see the whole call.** A `time` import at
line 27 was missed by `head -25` and briefly read as a missing import; this
`timeout=10` at the end of a call was missed by a six-line grep window. Reading
six lines around a match is reading a fragment, and a fragment of a function call
is not a function call.

### 42 - an internal listing read as a different instance, and a sentence written before the act

Two from one evening, recorded together because they are the same shape.

**The listing.** With the public name blocked, the hub's internal entry point
was probed: `http://192.0.2.39:3000/api/models` answered 200 with **12 models**
and no `CogVideoX-5b-I2V`. For several minutes that read as a *different
instance* - a staging copy - and publishing to it would have been silent and
wrong. It was the page size. `?limit=200` returned 47 with the same record ids
as the public hub. A first page compared with a whole catalogue is a fragment
compared with a thing (entry 41's rule, again): the number was true and the
comparison was not.

Now every publish command asks the registry for its listing at entry and
refuses one that does not answer in the hub's shape. The case it exists for is
an address that returns HTTP 200 with *something*.

**The sentence.** A report said *"I have disarmed the three chains that
publish"* - past tense - while all four were still running. It was composed
before the act, in exactly the form the house rule forbids for numbers: written
before the measurement. Nothing was harmed, because the interception fails the
handshake before any data is sent; the report was still false when it was read.

**The correction that matters for whoever reads the debt in six months.** The
interception was the LaLiga/Cloudflare judicial block applied by Spanish
operators during matches, not an attack. Its certificate is **self-signed by a
blocking device**, not counterfeit: nobody impersonated the hub, an appliance signed
its own name. The refusal was right either way - *bypassing an interception is
deciding alone that it is benign* - and the remedy was not to wait it out but to
stop taking the road it watches: the rack now publishes through its own
network (`docs/reference/workshop-layout.md`).

### 43 - a MAC prefix read as a machine

Diagnosing `SlowDownWrite` from the object store, the ARP table was read for
three addresses: the store (`bc:24:11:…`), the hub (`bc:24:11:…`) and the
export host (`b8:59:9f:…`). Two shared a prefix and the third did not, and that
became a topology in the report: *"three distinct machines - the store and the
hub are two VMs, the NAS is a separate Mellanox box."*

`b8:59:9f` is Mellanox's OUI. It identifies the maker of a network card. The card
is the hypervisor's own 100 Gbps link; the "separate box" was the same host the
two VMs run on, and all three sit on one ZFS pool - which is the fact the whole
diagnosis needed and the inference pointed away from. The owner established it on
the host. The conclusion drawn from the wrong topology (*"the store's trouble
is not the export's"*) was the opposite of true: they are the same spindles.

**The shape**: a number whose subject was never established, again. A MAC prefix
answers *who made this interface*; it was read as *what machine is this*, and
the answer to the cheap question was true. It is the same substitution as an
`ast.parse` read as *will this run* (entry 41) and a size read as *is this
complete* (entry 30).

**The rule**: an identity comes from the thing's own declaration - the host's
pool layout, the VM's config, a `hostname` - never from a property that merely
correlates with it. Where the declaration is on a machine you cannot read,
the cell says *not established*, and the report carries the topology as a
question rather than as a finding.

### 44 - a rule inferred from one incident whose cause was confounded

*2026-09-12, this machine.* After a double mains cut, the object store began
refusing three writes in four with `SlowDownWrite`, and a 118 GB upload crawled
at 398 kB/s. The diagnosis reached the pool: one rotational ZFS pool carries the
exports and every VM's disk, and a download, a build and an upload were running
at once. A rule was written the same hour - *"never a download, a build and an
upload at the same time; one pool writer at a time"* - turned into a serial
queue, endorsed by the supervisor, and then applied to everything heavy,
including the GPUs: four V100s sat at zero for hours behind the upload.

The rule was refuted on three facts, two of which were already in the report
that wrote it. (1) During the incident the host's I/O was near zero and the load
was falling: the pool was not saturated. (2) The store's `/minio/health/cluster`
answered 503 - it had marked its own drive as hung, and stayed in that state
until the owner rebooted the host, after which the first probe read 9.78 MB/s
and zero refusals. A wedged state, not a capacity limit. (3) The owner's
history: this machine had run three or four simultaneous copies for months
without an incident. An inference made in a panic does not hold against months
of practice.

**The shape**: a cause placed on a single point where two different rules
produced the same symptom. "Three writers on one pool" and "a store that has
marked its drive hung" both present as *every write is slow*; only one was
tested, by the serial queue "resolving" an incident that the reboot had
resolved an hour earlier. The queue was the vacuous gate: green because the
harmful state was already gone, read as proof that it had removed it.

**The rule**: a rule inferred from one incident is a hypothesis until a second
instance or a controlled measurement confirms it, and it is written as one. The
concurrency policy is withdrawn entirely; what remains is a **sensor** -
`tools/export_quiet.py` reads bytes off the export and refuses a heavy write
under 40 MB/s - and the one measured fact from a separate incident (2026-09-07:
`SlowDownWrite` on a 548 MB/s burst, settled by adaptive pacing from 40 MB/s).
A measurement in place of a policy. The withdrawal carries its reason so that
the rule does not return in six months under another name.

### 45 - a mention recorded under a key nobody stores

The ruling of 2026-09-12 says an unscreened seat *carries the mention where it
is recorded*. The launcher recorded each seat under the screen's own
de-duplication key - the constexpr kwargs of the launch - while Triton stores
the chosen configuration, and the replay cache writes it, under the autotuner's
SHAPE key (the `keys` arguments' values, then every argument's dtype). The
stamping in `capture()` matched `(kernel, repr(key))` across the two spaces and
never matched anything. Found by the production demonstration on 2026-09-13,
which is the only reason it was found: **three announcements, zero records
stamped**, the certified directory untouched - and a unit suite green around
it, because every unit test handed both sides the same key.

**The shape**: the weight dict's two key spaces (feedback of 2026-09-08), again
: a fact recorded in one key space and read back in another, with nothing to
say the spaces differ. **The rule**: a record and its reader share ONE key,
computed by ONE function; here `autotune_shape_key` rebuilds Triton's key from
the live arguments and every seat is recorded under it. The demonstration is
the gate: `unscreened_in_production.py` reads *demonstrated* only when an
announcement, a stamped record and an untouched directory all hold together.

### 46 - an oracle delivered, tested, and never joined to the provider it was written for

`kernels/oracles/conv2d_fp64.py` landed on 2026-09-12 with its own `ORACLES`
table and nineteen tests against torch at 1e-12, its docstring naming the
screen's uncovered 11.5 % as the reason it exists. The live screen's provider
(`kernels/screen_oracle.py`, merged from the other machine the next night) has
its own `ORACLES` table - GEMM only - and reads no other. Every convolution key
kept being announced *"no oracle for this kernel"* while the reason text said
the convolution family was the uncovered set and the oracle module said it was
the cover. Found by a test that failed on the merge for a different reason,
then by reading both tables side by side.

**The shape**: entry 17's - a helper whose every test passes can still have no
seam. **The rule**: an oracle is delivered when the provider CALLS it, and the
proof is a live screen line adjudicating a key of that family, not the module's
own suite. The two tables are now one at import (`ORACLES.update(...)`), and
the reason text names what is covered rather than what is not.

And the live proof found the second half the same hour: joined, the provider
was CALLED on every conv key and still returned None - it built its operand
dictionary from `tuner.nargs`, the POSITIONAL arguments, while `kernel_height`,
`stride_*`, `padding_*`, `groups` and `fp16` are constexpr launch KWARGS and
live in `meta`. A `KeyError` caught as "no reference", on every key, with the
provider's own three GEMM oracles unaffected because they need no constexpr.
The provider now takes the launch kwargs (`_call_screen_oracle` passes them to
a provider whose signature accepts them), and the test hands it a conv key
whose constexprs come only through `meta`.

### 47 - a screen de-duplicated by a key that ten shapes share

The correctness screen runs at `prune_configs`, once per autotune key, and kept
a `seen` set so a launch is never screened twice. The set was keyed by the
screen's own key - the constexpr kwargs of the launch. `real-esrgan-x4` meets
ten `conv2d_forward_kernel` shapes with one and the same constexpr tuple
(3×3, stride 1, padding 1, groups 1, `fp16=False`): the screen ran on the first
and returned the other nine unscreened without a line, and the run's log read
*"screening at key …"* exactly once for ten sweeps. Found on 2026-09-13 by
counting announcements against sweeps in a live log - one against ten - after
entries 45 and 46 had put the shape key and the oracle in front of the screen.

**The shape**: entry 45's, one step earlier - the same wrong key, used this
time not to record but to decide whether to look at all. **The rule**: a
de-duplication key is the identity of the thing de-duplicated; here that is
the shape key Triton stores the choice under, and the screen now de-duplicates
by it. And the converse record: a seat the screen DID adjudicate is now
written `screened: true` with its adjudicator's name, so a silent entry can no
longer be read as a verified one.

### 48 - a load filter applied in the graph's key space to the loader's keys

`consumed_weight_names()` (2026-09-09) hands the triton loader the set of
parameter names some op in the graph reads, so that a MoE build does not load
the experts its container's graph never routed to - a 38 % saving, measured. It speaks the
GRAPH's names. The loader filters the INDEX's keys by exact membership, and the
two spaces are joined only after loading, by `_reconcile_weight_keys`'s unique
suffix rule. Every key whose two names agree passed; the one whose names differ
by a prefix - `token_embed.weight` in the index, `encoder.token_embed.weight`
in the graph - was skipped before the reconcile could see it, and its first
consumer met `None`. Found on 2026-09-13 by Wan2.2-I2V-A14B's proof by run:
compiled rendered nine frames, triton died at `aten.embedding::0`, and
triton-sequential named the operand.

**The shape**: entry 45's, one layer down - a fact stated in one key space and
tested in another, with a count that agreed (242 consumed, 242 in the index)
and hid the one name that did not. **The rule**: a filter is applied in the key
space of the thing it filters; the consumed set is expanded into the loader's
space with the reconcile's own rule (`consumed_in_loader_space`) before the
loader sees it, single-part suffixes decide nothing, and the direction of doubt
is to load. The gate: the same proof, on the same container, in triton.

### 49 - a control arm that inherited the directory its isolation depended on

The paired campaign gives every arm of every repetition its own replay
directory, so a control arm sweeps instead of reading back what an earlier arm
wrote (entry 36's lesson, 2026-09-11). The directory is named from the output
path, and a second run into the same `--out` found the first run's
`B_replay_r0..2` already there: its control arm read every key back, swept
nothing, and the cell reported 0.85× - a "gain" of the directory measured
against a control that had done no work. It overwrote a clean 3.20× cell taken
forty-nine minutes earlier, and the document rendered the new number until the
count `keys 48/0` was read.

**The shape**: an isolation that holds by construction on a fresh path and by
nothing at all on an inherited one - the same defect as a scratch cache the
previous run left warm. **The rule**: the thing an isolation depends on is
checked at entry, not assumed from the name; a cold arm now refuses a replay
directory that already holds an artifact, names the path, and the deliberate
opening is `NBX_ALLOW_REUSED_REPLAY=1`. The overwritten cell is marked in the
campaign's `PERTURBED.json` with the clean numbers quoted from the run log,
and the document says the record measured nothing.

### 50 - a filter that knew one of the two readers

The triton weight loader takes `only=`, the set of weights the graph consumes,
and skips the rest - the saving is real (11.8 GB of unrouted experts on a
30 GB MoE component). Entry 48 fixed its key space. The full suite on that
tree then failed ten triton cells with the same two sentences: *"requires
embed_tokens weight"* on four VLMs, two audio-LLMs, a TTS backbone and a warm
serve, and `'NoneType' object has no attribute 'nbx_dtype'` at `aten.mm::0` on
both int4 builds. The graph is not the only reader of the weight dict. A
language model whose graph takes `inputs_embeds` never consumes its token
embedding - the flow handler reads it by name to build the context and the
tied logits - and an int4 build stores a consumed `X.weight` as three keys the
graph never names. Both were loaded before the filter existed; both went
missing the day it arrived, and the 04:28 suite the same night already showed
them under the noise of thirty-seven failures.

**The shape**: a premise stated as a law - *"a parameter no op consumes cannot
be reached by execution"* - true of the replay loop and false of the handler
around it. The join between the two key spaces was also a second rule written
beside the reconcile's rule, and the two disagreed on ambiguous suffixes.
**The rule**: ONE function binds loader keys to graph names
(`GraphExecutor.bind_weight_keys`, the reconcile's own three passes), the
filter is computed from it, every non-block key is loaded whatever the graph
says (what the flows read is never inside a block; what the filter saves is
never outside one), and a storage triplet is wanted through its stem. Gate:
`tests/unit/runtime/test_consumed_weights_reach_the_loader_key_space.py`,
seen red three of five on the old code; the regression cells are the proof by
run.

**Closed 2026-12-22**: the suffix and prefix reconcile is removed (red lines 22 and 23).
A loaded weight binds to the graph by its exact name, or by the tie its container declares
(`topology.json` `tied_weights`, read by `core/runtime/tied_weights.py`); the consumed set
joins the tie's stored weight, and any other name is refused at the weight bind. Gate:
`tests/unit/runtime/test_a_weight_binds_by_its_name_or_its_declared_tie.py`.

### 51 - an empty set read as no answer

`neurobrix upscale` under `CUDA_VISIBLE_DEVICES=""` - the cell the regression
suite runs to stand for a machine without a graphics card - died with *"No
CUDA GPUs are available"* at the first constant. The per-environment profile
tag (2026-09-05) returns None when detection fails, and it returned None when
detection SUCCEEDED and found nothing; the caller serves the shared
`default.yml` for None, which on this rack describes four V100s, and Prism
planned `cuda:0` for a process that could see no card. The cell had passed on
2026-09-03 and was red from the day the tag landed.

**The shape**: two different facts - *I could not look* and *I looked and
there is nothing* - collapsed into one value, and the fallback written for the
first applied to the second. **The rule**: an empty visible set is an
environment of its own, tagged `cpu`, with its own detected profile; None is
reserved for the exception. Gate:
`tests/unit/prism/test_an_empty_visible_set_is_a_cpu_host.py`, seen red on
the old code; the proof by run is the same cell.

### 52 - a green over zero cells

The budget-unified gate's second phase - the byte matrix over every model whose
strategy does NOT change, the safety net under the five pinned pairs - called the
campaign with `--machine` and neither `--models` nor `--family`. The tool's default
selection keeps the cached models whose family equals `--family`; unset, that is
no model at all. It printed the table's header, an empty body, and the script
printed `gate termine`. RUN.md read as a gate that had found nothing to differ.
Found by asking why a "matrix over the rig" had taken zero seconds.

**The shape**: a selection that can be empty, and a gate whose success is the
absence of a bad row - so an empty selection is indistinguishable from a clean
one. **The rule**: a campaign that selects nothing refuses at entry and names the
flags that select; and the gate script names its families. Gate:
`tests/unit/tools/test_campaign_refuses_an_empty_selection.py`, seen red on the
old selection; the matrix re-armed per family behind the suite re-run.

### 53 - "the engine skips those", written for two engines, true of one

Prism sizes a component by the weights its graph consumes, and the solver's
comment (2026-09-09) said *the engine skips those* - the unrouted MoE experts,
11.8 GB of 30.6 on DeepSeek-Coder-V2-Lite. The triton loader did skip them.
The compiled loader read every key of every shard, so the plan that placed
Qwen3-Omni's thinker at 5.2 GB on one 32 GB card was executed by a loader
that put 57 GB there. Four native cells of the suite died that way on a
quiet rig from a frozen tree, and the 15:20 run had hidden them behind a
foreign process's memory ("environment, not engine").

**The shape**: an equivalence between the two engines stated in prose beside
the code of one of them, with no gate on the other (R30's silent asymmetry,
in a loader rather than a kernel). **The rule**: the compiled loader takes
the same `only=` set, computed by the same function, and a test reads a
shard through it. Gate:
`tests/unit/core/test_compiled_loader_loads_what_the_plan_budgeted.py`,
seen red on the old reader; the proof by run is the four native cells.

### 54 - a set computed before the rewrite that adds its readers

The consumed-weight filter reads the FINAL graph, "after any fusion pass",
and for the llm family that is true: the MoE fusion runs at graph load. For
a MoE LM packaged under another family the fusion waits for the flow's
declaration at execute time - after the weights were loaded from the
un-fused graph, in which no op consumes the experts the container's graph never routed
to. The fused kernel then read them all, and Ming-Lite-Omni's first MoE
block met `'NoneType' object has no attribute 'data_ptr'` under triton on a
quiet rig, from a frozen tree, with the filter of entries 50 and 53 in
place. Prism sized the same component on the same un-fused graph: 5.2 GB
planned for Qwen3-Omni's thinker, 57 GB executed.

**The shape**: a set that is exact for the graph it reads and stale for the
graph the engine runs, because a declared rewrite comes later. **The
rule**: a rewrite that adds readers loads what it now reads - the declared
fusion recomputes the set and loads the difference through the engine's
own loader, in both engines - and Prism sizes the fused copy of a routed
component. (A first version moved the fusion into the factory; the review
found it read a path no package has and would have applied the LM's norm
to the talker's own router - the register's own class, caught before the
commit.) Gate:
`tests/unit/runtime/test_a_declared_fusion_loads_what_it_now_reads.py`,
seen red before the fix; the proof by run is the Ming triton cell.


### 55 - a waiter that watches the result and never the producer

A follow-on chain polled the campaign record for the line `== rejeu 2
termine` before taking the rig. The producer of that line - the rerun-2
chain - was killed by PID at 17:12 on 2026-09-13, a few seconds AFTER its
pytest had finished and written its complete output, and before the chain's
own closing echo. The waiter kept polling for a line no process would ever
write: four V100s idle from 17:12 to 21:25, found by the session that
resumed after a connection cut. The record itself was complete (8 failed, 1
passed, in `suite_rerun2.log`); only the marker was missing.

**The shape**: a waiter whose only test is "is the result here yet?" cannot
distinguish *not yet* from *never*. It has no liveness on what it waits for,
so a producer that dies after succeeding - or before starting - starves it
silently and for ever. Entry 4-of-the-chain-rules ("a DONE marker is written
only on success") is right and does not cover this: the job succeeded, the
marker-writer was what died. **The rule**: a waiter checks that what it waits
for is still producing, not only that the result is absent - it holds the
producer's PID (or a heartbeat the producer refreshes) and turns into a
refusal, with the producer's name and last sign of life, the moment the
producer is gone without its marker. Gate: `tools/wait_for.py` (shared
brick, seen refusing on an injected kill of the producer), and every chain
armed from this entry on waits through it rather than through a bare
`until grep -q` (the chain already running at 21:26 keeps its bare loops;
the first user of the brick is the post-certification waiter of the same
night). Written 21:25 by the resumed session; the brick and its injection
land with the commit that carries this entry.

### 56 - a directory keyed by a profile two memory classes share

The certified autotune directory is keyed by `(vendor, profile, kernel,
dtype, shape)`, and the profile is the vendor profile FILE in force -
`nvidia/volta.yml`, one file for this rack's two V100 SKUs (16 GB cards 0
and 1, 32 GB cards 2 and 3). The lookup read nothing about the executing
card (`kernels/autotune_certified.py:lookup`, before this entry), so an
entry proven on one memory class was served as-is to the other. The proof
recorded only `machine.hardware_profile`, a name that says the memory for a
pinned card (`auto-v100-16gb-16g`) and, for a rig-wide run, the SUM and the
first card's model (`auto-4xv100-16gb-96.0g`) - the card that ran is
unknown there. Counted on the 7 191 entries at 21:45: 5 644 proven on a
16 GB card, 17 on a 32 GB card, 1 530 on the rig with the card unknown.

**The shape**: an instrument whose key omits an axis on which its claim is
made, so two different claims read as one entry and the record cannot say
which was proven. **The rule**: a proof says which card's memory it was made
on (`proof.machine.device = {ordinal, visible_devices, name, memory_mb}`, read
from the card the certifier's inputs were placed on - the ordinal is the CUDA
ordinal in the visible set, the visible set is written beside it, and the
memory is what the class reads), an entry carries one certification
per memory class (`variants` by `<N>g`), the lookup receives the executing
card's class (its tensor's device, read in the Prism profile) and serves only
what covers it; an unknown class - the proof's or the card's - is served
nothing and said in clear (`certified for 16 GB, this card is 32 GB, not
served`). Legacy proofs are read by their profile name where it is a single
card and stay `?` where it is the rig: those 1 530 serve no card until
re-proven. Gate:
`tests/unit/kernels/test_an_entry_serves_only_the_memory_class_it_covered.py`
(12 tests, seen red before the code existed). The measurement this entry
does NOT contain: whether a config proven on 16 GB differs from one proven
on 32 GB for the same shape - same GV100 die, same locked clock, only the
HBM differs; expected identical, to be measured on a 32 GB card when one is
free, and the coverage certified regardless because the rule is coverage,
not expectation.

### 57 - a measurement that exists only where it was made

The certifier writes its directory entry by entry, atomically per file, and
nothing carried those files anywhere until the pass ended and a person
committed them. Three mains cuts in three days (2026-09-11, 09-12, 09-13
23:45 UTC) each found hundreds of certified entries on disk and nowhere else
: 971 on the Friday, 1 222 on the Saturday night, every one verified whole
after the cut (`efa19f5`). They survived by the file system's journal. A
truncated write at the wrong moment would have cost a file; a dead disk, the
pass; and each cut cost the hours it took a person to come back, verify, and
commit. The clock lock had the same shape: it was restored by the memory of
whoever woke up after the cut, three times, and the door refused every timed
run in between.

**The shape**: a result whose only copy is on the machine that produced it,
in a state a cut can reach at any moment, while the process that could have
carried it elsewhere waits for the end of a pass that takes hours. Not a
vacuous gate but its neighbour - a gate (`autotune check`, the door
`rig_clock.py`) that was right and could not act, because the act was left
to a person. **The rule**: what a long run produces is carried off the
machine WHILE it runs, by a process that holds the producers and runs the
gate before each carry - `tools/certified_checkpoint.py`, one per
repository, an interval or the producers' death as its trigger, every
remote pushed and READ BACK, a refused file named and left; a cut then costs
one interval, not a pass. And a state the system must be in at every boot is
put there BY THE SYSTEM at boot - `tools/systemd/nbx-rig-clock.service`
runs `rig_clock.py --restore` after the driver, applies the protocol to
every card, reads every card back, and refuses if one did not take. Gates:
`tests/unit/tools/test_the_certified_directory_is_checkpointed_while_written.py`
(7 tests; the gate-refusal and no-card-door injections seen RED 2026-09-14
00:03-00:05 - the door test's first form was itself vacuous and is recorded
in its docstring), `test_rig_clock_door.py` (restore: a driver that says
"All done" and changes nothing is refused, seen RED with the read-back
neutralised). Proof on the rig, 2026-09-14 00:04: card 1 set to 1312 by
hand, `systemctl restart nbx-rig-clock`, all four cards read 1290.

**Measured 2026-09-14 00:08-00:14 UTC, the measurement entry 56 said it did
not contain** (`tools/memory_class_sample.py`, campaign
`2026_09_13_certification_tail/sample_16_to_32`): the first 50 matmul census
keys certified on card 2 (32 GB, pinned, tree 95c64aa, clocks 1290/877 read
on every card, no throttle reason active) against the directory's 16 GB
entries for the same keys (certified 2026-09-07 00:07-00:26, same engine
0.5.3, same Triton 3.6.0): **37 keys choose the same configuration, 13 a
different one, 0 without a counterpart** - and the 32 GB card's best time is
**1.11x to 1.19x the 16 GB entry's on every one of the 50 keys (median
1.175)**. The expectation "identical" is contradicted twice, and the rule
(coverage per class, never expectation) was the right one for a reason the
entry did not know. What this does NOT yet say: whether the 17 % is the card
or the day - the 16 GB side was measured a week earlier under conditions this
record does not hold. The control is queued behind the certification on card
0 (`guard_after_card0.sh`: the same 50 keys on a 16 GB card today, against
the same 09-07 entries); until it reads, the 17 % is UNADJUDICATED between
"the 32 GB SKU is slower at the same clock" and "the rig was slower on 09-07".

**Adjudicated 2026-09-14 01:47 UTC - it was the day, not the card.** The
control (`sample_16_control_card0`: the same 50 keys certified on card 0,
16 GB, idle, at 1290/877): against the directory's 09-07 entries for the same
class the 16 GB card today reads **median 1.176× (1.113–1.194)** - the same
figure the 32 GB card read at 00:13. And the 32 GB draft against the 16 GB
draft of the same night: **median 0.998 (0.976–1.008), 39/50 same
configuration** - the two SKUs agree at the same locked clock, as the die
says, and the 11 configurations that differ are near-ties inside the timer's
noise (the 32 GB draft differed from the 09-07 entries on 13, the same
level). What differs is the 09-07 measurement itself: **5 628 of the
directory's 8 515 proofs are of 2026-09-07 and record no clock** - they were
made five days before the clock door (`0a4dacb`, 09-12) and the certifier of
that day did not write `clocks_mhz`. The ratio 1.176 is within 1 % of
1530/1290 = 1.186, the V100's boost over the protocol lock; that the rig was
unlocked on 09-07 is the likely reading and is NOT proven (nothing recorded
it). Their deviations stand (numerics do not depend on the clock); their
timings are not comparable with any proof made behind the door, and the
configuration each chose was chosen at an unknown frequency. The rule that
follows: a proof without a recorded clock is re-proven at the protocol clock
when a card of its class is idle - the two 16 GB cards are, tonight.

Second control, card 1 (16 GB, 02:03-02:09 UTC, same 50 keys): 1.174×
(1.110-1.187) against the 09-07 entries; 0.998 against card 0 the same
night; 1.000 against the 32 GB card. Three cards in one night agree to 1 %;
the 09-07 proofs alone read 17 % faster. And the configuration chosen agrees
between two 16 GB drafts of identical conditions on 34 of 50 keys, between the
32 GB and either 16 GB draft on 37-39 - so a certified choice is stable on
about seven keys in ten and a near-tie the timer decides on the other three,
which is what the catalogue's "certified choices contradicted by the runtime
sweep (near-ties)" column has been counting.


### 58 - a build at a small shape, and an index that wraps at a large one

`mochi-1-preview` died on CUDA error 700 at `aten.mm::1` of its VAE at every
attempt since 2026-09-10 (D-MOCHI-CUDA-700-AT-MM). Two `compute-sanitizer`
runs - 7 200 s on 09-13, 18 000 s on 09-14, cards 2+3 - ended on their
budget with the run's log silent and no error summary: five hours of
instrument, nothing measured. `--triton-sequential` with
`CUDA_LAUNCH_BLOCKING=1` named the op in 19 minutes: the matmul at
M=1 068 480 × N=2048, fp32 out - 2 188 247 040 elements, past 2^31. The
kernel computed `stride_cm * offs_cm` with `offs_cm` an int32 arange; past
row 1 048 576 the product wraps negative and the store leaves the
allocation. The build saw M=33 264. Upstream: triton-lang/triton#832
("index computations are done in int32 even for large tensors" - intended
C semantics, the maintainer's word), fixed the same week by three other
projects (comfy-kitchen#172 on Triton 3.6.0, Triton-distributed#209,
FlagGems#6083) with the same in-kernel `.to(tl.int64)`.

**The shape**: a kernel proven correct at every shape a build or a census
ever presented, and wrong at the first shape whose element count crosses a
power of two no test had reached - the register's "shape it runs at"
class, at the scale of an integer type. **The rule**: an index computation
that can exceed 2^31 is done in 64-bit at the site that can exceed it, and
the gate is a shape chosen to cross the boundary
(`tests/unit/kernels/test_a_gemm_beyond_two_billion_elements.py`:
M=1 100 000 × N=2048, K=64, fp16 - 2 252 800 000 elements, C 4.5 GB, the
rows before, at and past 1 048 576 checked against a host product; seen
RED 05:37 UTC on the kernel as it was - the same error 700 - GREEN after).
The cost was measured, not assumed (ptillet's register-spill warning is
about matmul, and no Volta number existed upstream): the same 50 matmul
keys certified on card 2 before and after, same card, same locked clock -
best time after/before **median 0.996 (0.980–1.020)**, 38/50 same
configuration (the noise level of two identical drafts, entry 56), every
deviation within tolerance; and three models with the setting pinned
(`NBX_DISABLE_AUTOTUNE=1`, card 3) - TinyLlama, Kokoro, Sana MultiLing at
4 steps - **byte-identical** before and after. And the instrument lesson
beside it: a memcheck that returns nothing in five hours is not "still
running", and the engine's own op-by-op mode with launch blocking is the
first instrument for a fault, not the last.


**The class, the same night (06:08-07:10 UTC).** With the GEMM fixed, the
op-by-op run went past `mm::1` and died at `aten.add::14` - the broadcast
variant of `add`, whose sibling had been widened by hand in May (Sana 4K
VAE) while it had not: the same bug written twice is a missing brick. An
audit found the int32 form `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` at
**152 sites in 105 kernels**; all were widened at once, at the program id
(`pid.to(tl.int64) * BLOCK_SIZE + …`, FlagGems #6083's form). The first form
tried - casting AFTER the product - was wrong, and its source-reading gate
was green over it: the product `pid * BLOCK_SIZE` had already wrapped
before the cast, and the 2.25e9-element fill still faulted on card 2
(06:31). A gate that reads text proves the text; the GPU test beside it
(`test_a_flat_kernel_beyond_two_billion_elements.py`: ones, a transposed
materialisation, an add over 2 252 800 000 elements, the elements before,
at and past 2^31 read back - RED on the tree of a1d14f3, GREEN after)
proves the arithmetic, and the gate now refuses both forms. Measured: four
models byte-identical before and after with the setting pinned (TinyLlama,
Kokoro, Sana MultiLing at 4 steps, whisper-large-v3-turbo, card 2), and
their timings within 3 % over three warm runs of the after arm (the first
after run pays the recompilation of every changed kernel and is not a
measurement of the kernel).


**The tile forms, 07:33-07:45.** Past `add::14`, the op-by-op run died at
`aten.native_group_norm::26`: `chan_start * HW` and `batch_idx * C * HW`,
products of program-id-derived scalars with dimensions - the same wrap, in
the tile form no arange-regex could see. Rather than a third sweep for a
third spelling, every `tl.program_id(...)` in the kernels now reads
`.to(tl.int64)` at its source (293 sites in 157 files): every offset
derived from a program id is 64-bit by construction, and the gate refuses
an int32 program id. Beyond-2^31 tests: GEMM, the flat kernels,
group_norm (N=1, C=64, HW=35.2e6).

### 59 - an instrument that keeps measuring after its context died

The certifier that re-certified the speech leg's keys on card 1 (07:09-07:38
UTC) met, in the middle of its list, a matmul of 2 188 247 040 output
elements on a tree whose kernel still wrapped (`suite_969eb9d`, before
a1d14f3): CUDA error 700. The CUDA context is then dead - sticky - and
every later launch and malloc in the process fails with the same code. The
certifier counted the fault as one FAILED key and went on: **227 further
keys were reported FAILED, each with "GPU malloc failed (error 700) for
256 bytes"**, a fault that happened once written 228 times, and 227 shapes
that were never measured recorded as if they had been tried. The 453 keys
certified before the fault stand (their proofs re-read); nothing after it
was a measurement.

**The shape**: an instrument whose failure handling treats every failure
as local, when one class of failure ends the instrument's ability to
measure anything at all - the census after that point is a list of the same
sentence. **The rule**: a failure that poisons the process stops the run at
once, names the key it died at, and exits non-zero; what was measured
before it stands, and the summary says where to resume. Gate:
`tests/unit/kernels/test_the_certifier_stops_at_a_sticky_cuda_error.py`
(three tests; `sticky_cuda_error` forced false seen RED 07:44 UTC). The
lost 227 keys are re-certified on the fixed tree - the small ones on a 16 GB
card for the class the guard needs, the Mochi-size ones on a 32 GB card, the
only class that can hold them.

### 60 - four green tests beside a rule wired into the wrong map

The rule "an uncalibrated component's activations are estimated in fp32,
the conservative path's dtype" shipped on 2026-09-16 with four green tests
and one injection seen red. Every test called the helper that decides the
dtype; none called the solver that consumed it. The helper was wired into
`_resolve_component_dtypes` - the per-component map that sizes the WEIGHTS
and that the executor takes as the component's dtype - not into the
activation estimate. The 56-container `--explain-plan` sweep, run before the
commit because the owner's rule says a plan is budgeted under the model
that executes it, read **thirty weight bills doubled and nine strategies
moved** (Qwen3-30B's 57 GB of fp16 weights planned at 115 GB; Ming and
Qwen3-Omni pushed from block_scatter to lazy_sequential by weights that do
not exist). Rewired to the activation estimate alone; a fifth test now calls
the map and asserts the weights' dtype is untouched - it was RED on the
first wiring.

**The shape**: a helper tested in isolation is proven correct; where it is
CALLED FROM is a second claim nothing tested - the same class as entry 17
(a helper whose every test passes can still have no seam), from the other
side: the seam existed and led to the wrong consumer. **The rule**: a change
that adds a decision to a computation tests the computation's OUTPUT (here:
weights unchanged, activations moved), not only the decision. And the
measurement that caught it - the sweep - is not optional when the change
moves a plan: it is the gate the owner named.

### 61 - a comparison of two absent keys, read as "identical"

The CogVideoX-2b fingerprint walk (2026-09-16) compared the two runs' op
records on a key named `sha256`. The instrument writes `sha`. Every record's
`sha256` was None on both sides, None equalled None 39 116 times, and the
walk printed **"IDENTICAL op by op"** for two runs whose videos differed in
99 % of their pixels. Read on the right key an hour later: the first
differing op is `aten.view::2` [26, 16, 60, 90] - the initial latent - and
32 412 of 39 116 ops differ after it. The cause (a seedless request's Triton
stream ran unseeded: a present-None slot shadowed the default, and the
default was read from the container instead of the merged defaults) was
within reach of the first walk; the absent key hid it behind the most
reassuring word the walk could print.

**The shape**: entry 17's family from yet another side - an absent key is
silence, and silence compares equal to silence. **The rule**: a comparison
REFUSES when the field it compares is absent on either side (the re-read
script does; the walk did not), and a verdict of "identical" over N records
states what it compared - `hashed elements per op` beside the count. The
memory that names the key (`sha`) was written in April; the script was
written from the head in September.

### 62 - a capability probe that compiles is not a probe that executes

Found on the Mac (2026-09-16): the Metal fork chose `-std=metal4.1` because a
probe COMPILED under it - and the GPU runtime rejected the metallib it
produced. A probe that compiles proves the toolchain accepts the syntax; it
proves nothing about the device running the artefact. The same day this rack
measured Triton 3.8.0's bundled `ptxas` the other way round - compiled a
`.target sm_70` PTX, then EXECUTED the kernel suite (943 passed) and TinyLlama
on the V100s with bytes compared to the old stack - and that is why that
reading holds. The stack door (`tools/stack_door.py`) was extended in the same
spirit: the wheel's arch list says what it was built for; a cuDNN convolution
and a cuBLAS matmul RUN on every card say what serves it.

**The rule, general**: a capability probe - architecture, shared memory, a
dtype's native support, tf32, bf16, anything that decides a code path -
EXECUTES the path it decides and VERIFIES its result against a reference;
compiling, linking or loading are not evidence. **Census on the CUDA side of
this trunk (2026-09-16)**: the launcher reads compute capability and shared
memory from the DRIVER (attributes, not probes); native bf16 is a hardware
profile flag (`config/vendors`), not a probe; the reduction tile is a
backend-capability table; the certification screen executes every setting
against the fp64 oracle; a candidate configuration is timed by running it.
No compile-only probe found here; the one that fit the shape sits in the
Metal driver's standard selection and is being converted where it lives.

### 63 - four days of "proven by execution" that no one had looked at

Between 2026-09-12 and 2026-09-16 this project wrote *proven by run* on model
after model. Every one of those proofs was a NUMBER: a byte gate between the
Triton arm and the PyTorch arm, a PSNR against another arm, a pixel-dynamics
range, a wall clock. Not one artefact had been opened - no image looked at, no
text read, no sound heard. And a byte gate cannot see a defect present on both
sides: one broken graph upstream breaks both arms identically and the matrix
prints **IDENTICAL**, which reads exactly like success. The register already
held that shape under *the contaminated oracle*; what was missing was the
positive rule that would have forced the look.

The owner's form, and it is R29 hardened rather than a new rule: **a line is
PROVEN only when an artefact of a REAL request - never a build stimulus - has
been judged by an instrument OUTSIDE the engine, and the verdict is written
beside the file.** Outside means: a text is read, and code it contains is
EXECUTED; a transcription is compared with a text known in advance and with a
third-party ASR; a synthesised voice is read back by that ASR and the words
compared; an image is looked at for the thing the request asked for, with the
degeneracy facts beside the look; a sequence of frames is watched as a
sequence. Agreement between two arms of this engine is an AGREEMENT - a
measurement, named as such in the document, never a proof. And the consequence
that was not being drawn: **a degenerate artefact is an open defect, ahead of
everything else in the queue**, not a table line.

The first application (`nbx/campaigns/2026_09_16_vitrine`) paid for itself in
nine seconds: the standing belief that `real-esrgan` had been "rendering white
on both arms for four days" was false. On a real photograph it returns the
input's scene at four times the size, correlation 0.998 with the bicubic
reference, 199 358 distinct colours. What the record actually held was a
different, closed defect on `swin2SR-x2`; the upscaler's byte-matrix cells had
been run on a 64×64, 138-byte fixture and reported *identical* - an agreement
between two arms about a toy. Nobody had opened the file.

**The rule's own trap, seen in the same hour**: the degeneracy facts for that
photograph read *417 uniform rows of 1792* - 23 % - because a studio photograph
has a white background, and the input carries the same 23 %. A threshold alone
would have called a correct artefact degenerate. The numbers bound the look;
they do not replace it, in either direction.

### 64 - a guard that scanned the wrong level, and had therefore never seen anything

`tools/skips_that_hide_a_red.py` exists to find the form where a red becomes a
skip: a catch-all `try` around `from x import a`, so the absence of `a` - the
function under test - reads as the absence of a machine. It scanned
`tree.body`, with the comment `# MODULE level only`. The form it hunts is
almost always written INSIDE a test or a fixture, so on 2026-09-16 the scan
reported **0 findings across 274 test files**, and a walk of the whole tree
reported **20, in 17 files** - every one of them invisible to it since the day
it was written. A clean report from a guard looking at the wrong level is
indistinguishable from a clean tree.

Found by applying, to our own tools, a rule the repository's new second reader
carries in its configuration: *any guard or predicate that inspects only
top-level structures when the thing it guards can be nested*. The same class as
entry 17 - a helper correct in isolation, wired where nothing reaches it -
except here the helper was reached, ran on every file, and answered zero.

**The rule**: a guard states the DEPTH it inspects, and the test that lands with
it injects the thing it guards at a depth greater than one. The detector now
walks (`risky_guards`, any depth), and its test injects the nested form inside a
function and inside a class body, seen red against the old scan.

**The twenty it now sees are a finding of their own**, filed as
`D-SKIPS-THAT-HIDE-A-RED-TWENTY-GUARDS`: each is a named import inside a
catch-all, and the fix is scope, not removal - guard the package import, import
the names inside the test where a missing one fails.

**CLOSED the same day.** All twenty scoped, the scan reads zero, and the unit
suite under the device door went from 56 failures to 50 - none new, six gone.
Two of the twenty were more than a scope fault and are recorded here because
they were found by doing the work, not by reading it:

* `test_autotune_correctness_screen.py` guarded five tests behind
  `_detect_gpu_backend() is not None`, which answers **which backend this build
  can address** - a fact about the install. It answered "cuda" on a machine with
  no visible device and the five tests failed at their first allocation with
  `cudaErrorNoDevice` instead of skipping. That is entry 62's class exactly, a
  probe that compiles standing in for a probe that executes; the probe now
  allocates one element and frees it.
* `test_gather_scatter_oob.py` declared its device probe BELOW one of the tests
  that opens a device, so that one ran unguarded while its two siblings skipped.
  Order of declaration decided which tests were protected.

And the detector itself was one entry short of correct: it walked the whole
`ast.Try` node, so an import in a HANDLER - `except Exception as exc: from x
import E; assert isinstance(exc, E)`, which NARROWS a broad catch - counted as
a swallowing guard. It walks `node.body` now; a nested handler inside that body
is still counted, because an exception there does reach the outer catch-all.
Both directions land with their injection.

### 65 - a door that copied its authority's list, and refused what the authority accepts

The rebuild door asks "is there a COMPLETE snapshot here?" before it spends a
card. Its format test listed four layouts: a diffusers pipeline, a transformers
model, a NeMo archive, a NeMo directory. The build toolchain's own detector
accepts a fifth - BARE_WEIGHTS, a `.pth`/`.pt`/
`.safetensors`/`.ckpt` with no config of any kind - which is how every upscaler
in the catalogue ships. So on 2026-09-16 the rebuild of `real-esrgan-x2`
stopped with **"no COMPLETE snapshot on the export or in the download
directory"** while the checkpoint sat in the directory it had just been handed,
and the same refusal had been waiting for every upscaler since the door was
written.

This is the mirror of the usual entry and belongs in the same register: a gate
whose green is empty here has a red that is empty, and a false refusal costs
what a false pass costs - a card idle, a repair postponed, and a message that
reads like a fact about the disk. What makes it the same class is not the
direction, it is the cause: **the door held a COPY of a rule whose authority
lives elsewhere.** Four of the five layouts were transcribed correctly. The
fifth had never existed at transcription time, and nothing re-reads a copy.

**The rule**: a door that reproduces another component's decision names that
component and re-reads its input, never its conclusion. Where the authority
cannot be imported (this one lives in the separate build toolchain), read the
DECLARATION the authority reads - here the registry entry, which names the
checkpoint file for exactly the models that ship as one, because several
variants share one upstream repository and only the entry says which is which.

The fix admits bare weights **only** when the registry names the checkpoint and
it is present, which is also what keeps the guard the door was built for: a
stopped diffusers download (Sana 4K, 6 GB of shards, no `model_index.json`,
2026-09-07) is bare weights too and declares no checkpoint, so it stays refused.
Landed with both injections seen red -
`tests/unit/tools/test_snapshot_bare_weights_is_a_format.py`: the old four-layout
form fails the upscaler case, and a naive "accept any bare weights" fails the
stopped-download case and the wrong-variant case.

### 66 - a census that followed symbol ids where the thing that can be lost is a dimension

`tools/where_the_symbol_chain_breaks.py` follows each declared input symbol
through a graph and names the operator where its expression became a literal.
Its second run reported **167 breaks and 82 symbols never carried**, with
`aten::view` at 78 - and among the twenty cleanest of those breaks stood
TinyLlama, DeepSeek, Voxtral, VibeVoice, canary-qwen, granite-speech and every
T5 text encoder in the catalogue, all with the same `[1, S, C] -> [S, C]`
flatten said to have frozen `seq_len` at 23.

Those models run at seq_len ≠ 23 every day. Opening ONE of the twenty against
its graph took a minute and dissolved all twenty: the view's arguments record
`{"type": "mul", "left": s0, "right": s1}` in full. The census was following
`s3` - `seq_len` declared a SECOND time, on `position_ids` instead of
`input_ids` - which no operation names, because the container builder bound the expression
to `s1`.

**The rule**: what can be lost is a DIMENSION, not a declaration. A container builder
declares one symbol per input that carries the dimension, so any instrument that
iterates over declarations counts a model's `seq_len` once per input and reports
the unreferenced copies as losses. Group by the dimension (name and build-time value),
and a carrier of any member carries it. **102 of the 447 declarations are
duplicates** - and every gate that reads the declaration has been counting them.

Corrected: 345 dimensions, **111 breaks** (not 167), **48 never carried** (not
82), `aten::view` **36 in 20 components** (not 78 in 38). The ranking survived;
the magnitudes did not, and a report had already been written with them.

The general form, and the reason this entry sits beside 64 rather than
elsewhere: **the first count that looks like an answer is the moment to open one
row against the source.** Both errors of this census - axis indices read as lost
expressions, then aliases read as lost dimensions - inflated the number and left
the ranking intact, which is exactly the shape that survives a sanity check.

### 67 - the gate that could not see the repair it exists to recognise

The rebuild gate's whole vocabulary - `witnessed`, `symbolized`, `re-expressed`,
`slice-end-symbolized` - reads one transition: a shape argument that was a
literal is now an expression. It reads it by checking that **the expression's
build-time value equals the old literal**, which is exact and correct as long as both
graphs were built at the same stimulus.

On 2026-09-16 the repair WAS the stimulus. `real-esrgan-x2`'s pixel-unshuffle
went from the literal `32` (64//2 at a 64x64 build stimulus) to `floordiv(s1, 2)` of build-time value
`56` (112//2 at 112x80). 32 ≠ 56, so the classifier scored the transition it is
named for **zero symbolized**, counted every recorded shape in the graph as a
change it could not classify - **2193 beyond annotation** - and the gate answered
**FAIL** on a repair that is correct and proven by artefact at three sizes.

The sibling case makes the shape of the blindness plain: `real-esrgan-x8`, the
same rebuild, came back **byte-identical on both arms** - the strongest evidence
a gate can be handed - and was also refused, by the same count.

**The rule**: an instrument that compares two artefacts states the invariant its
comparison assumes, and detects when that invariant does not hold instead of
reporting a number computed under it. A count taken under a broken assumption is
not evidence of anything, and it may not read as a refusal. The gate now detects
a stimulus change, names which dimensions moved and what the bytes did, and
leaves the verdict to the artefacts. What refused before still refuses: a
corrupted dim, a routing field removed or changed, a run that failed.

This is the mirror of 65 in the same way 65 is the mirror of the rest - a false
refusal costs what a false pass costs, and here it would have cost the repair.

### 62 (addendum, 2026-09-16 evening) - the census that answered "none" had a scope, and the instrument now says it

Entry 62's census read the ENGINE and answered "no compile-only probe found
here". It was right about what it read and it did not read the probes that decide
whether a TEST runs - which is where the next one was, the same day:
`test_autotune_correctness_screen.py` gated five tests on
`_detect_gpu_backend() is not None`.

**The finding underneath it is worth more than the instance.** That call OPENS THE
DEVICE on Metal - `metal_device_available`: *"it opens the real device rather than
checking for the import, because a machine with the bindings and no usable GPU
must not be reported as ready"* - and on CUDA and ROCm it succeeds when the
vendor's runtime LIBRARY loads. So **the same call is an executing probe on one
backend and a naming one on the others**, and nothing at the call site shows which
one you got. Measured in one line under the device door: the probe answers `cuda`
while `DeviceAllocator.device_count()` answers `0`.

Three things landed rather than a reading:

* the function now says at its own definition what it does NOT answer, and names
  `DeviceAllocator.device_count()` - which asks the driver - for callers who mean
  "can I run here";
* `tests/unit/kernels/test_naming_a_backend_is_not_finding_a_device.py` pins the
  asymmetry by asking both questions in a child process with no device visible, on
  a host that has one, and skips where the premise does not hold. Seen red against
  a `device_count` that answers from the install instead of the driver;
* `tools/probes_that_compile_without_executing.py` makes the census repeatable -
  it classifies every function whose name announces a capability decision as
  EXECUTES / DETECTS ONLY / DELEGATES / UNCLEAR, excludes the vendored reference
  tree, and exits 0 because it is a census and an exit code would turn eight
  benign candidates into an alarm.

Re-run over the trunk after the conversions: **8 DETECTS ONLY, all read, none a
device-capability probe** - three ask about a tokenizer, a cache and a DAG; two
are honest pre-filters (`_triton_cpu_available`, `triton_metal_available`) whose
refusal names the install command; three ask whether a FILE is present.

**The rule, sharpened**: "a capability probe executes" is satisfied PER BACKEND,
not per call site. A shared probe that executes on one backend and reads a name on
another must say so where it is defined, because no caller can see it.

### 68 - a guard whose constants were a written list, and the eleventh model it knew nothing about

The build stimulus for the upscaler family was moved to 112x80 on 2026-08-29 to clear the
collisions that had frozen `real-esrgan`'s spatial dims. The choice was correct and the reasoning
was written out in full: window areas (49, 64, 144, 256, 576, 1024), relative-position table
sizes (225, 529, 961), "the usual embed/feature widths (48, 60, 64, 96, 180)", and the scale
multiples of each.

**Every one of those numbers is a constant in code answering a live question.** The list was
right for the ten upscalers that existed when it was written, and it says nothing about the
eleventh. Worse, it was not even complete for the ten: reading the constants OFF THE MODELS
instead, on 2026-09-16, found that nine clear 112x80 and **`real-esrgan-x2` does not** - its
width times its own scale, 80 x 2 = 160, is the RDB dense-concat width (64 + 3x32) carried by 69
of its convolution weights. The container whose renders were proven correct at four sizes that
same evening sits on a stimulus the rule refuses. Its correctness there is luck, not a property,
and that is the whole distinction this entry exists for.

**The rule**: a guard that must avoid a model's constants READS THEM FROM THE MODEL. Parameters
and buffers for what the graph's literals are made of; the configuration's own integers, and
their squares, for what a view computes from a side and never stores (a window area). And it
holds over the scale multiples, because the collision that cost HAT on 2026-08-27 was with the
build-time OUTPUT size, 64 x 4 = 256 - a number the old list had to be told and the new rule finds,
because `hat-l-x4` carries 256 as a parameter extent.

Landed in the build toolchain as `stimulus_collision.py` (`cad67f7`), where the stimulus is
corrected at the source rather than left to a default's luck: clean models are returned unchanged
so they rebuild byte-identically (R27), and `real-esrgan-x2` moves to 112x144. Seen RED on the
real 64x64 case against that model's measured extents, with both of its reasons - the square and
the 64 - and on three injections: the scale multiples ignored, the extents taken from a written
list, the square rule dropped.

**Why it is not the spatial net (b69e51c) again.** The net catches a graph where a dimension ends
up named NOWHERE, which is the loudest outcome and not the only one: a collision can freeze ONE
expression in a graph that carries the dimension elsewhere, and the net sees nothing at all. The
net is downstream and after the fact; this is upstream and before it.

### 69 - a negative control that upstream switched off, and a table that kept printing verdicts

`tools/r33_execution_proof.py` runs each step of the engine's Triton startup in a fresh
process with a cold cache and asks whether `torch` is in `sys.modules` at the end. A table
where every line reads `False` and nothing CAN read `True` measures nothing, so the file
carried a negative control, and the control was Triton's own `kernel[grid]` - whose C++
argument binder imported torch on every backend. That was true, and it was the reason the
NeuroBrix launcher exists.

Upstream made the CUDA driver probe native in Triton 3.7 (triton#9578, #10935). On the
candidate stack's 3.8.0 the control reads `False`. **Nothing announced it.** The table went
on printing a verdict every run, having lost the ability to detect torch at all - every
`False` above it now unfalsifiable, and read by anyone opening the file as thirteen proofs.

The control was chosen from the world outside the repository, and the world moved. The
replacement cannot: it is a bare `import torch`, whose reading is a property of the harness
and of nothing else. The old row is kept one line above as an OBSERVATION - it is still
interesting that upstream no longer pulls torch in - but it is no longer load-bearing.

**The rule**: a control's job is to prove the instrument can still fire. Build it out of
something YOU own. A control that depends on an external implementation detail is a gate
whose off-switch is in someone else's repository, and it will be thrown without a message.

Seen red on the injection that restores the old control (`test_the_last_case_is_a_control_that_cannot_go_inert`).

### 70 - "could not run here" read as "torch was here", on every CUDA box, for weeks

The same file, same day. Its verdict was one line:

```python
clean = all(not t and not e for _, t, e in owned)
```

`t` is "torch was present". `e` is "this step did not run". Two Metal steps in the table
compile to MSL through our own driver, and a CUDA box has no Metal device, so those two rows
error **every single time they are run here**. Folding `e` into `t` meant the table printed
`*** R33 VIOLATION ***` on every CUDA run since the Metal rows landed.

Measured 2026-09-17 on both stacks, one variable apart, while verifying an unrelated launcher
change: candidate stack `*** R33 VIOLATION ***`, old stack `*** R33 VIOLATION ***`, and
**torch appeared in zero owned rows on either**. The alarm had no relationship to its subject.
A verdict that is red whatever happens carries exactly as much information as one that is
green whatever happens, and costs more, because it trains its reader to scroll past it.

The fix is NOT "an error is benign". That swaps this failure for the register's most expensive
family - a step that quietly stops being measured would then read exactly like a step that
passed, and silence and success would again be one reading. Three outcomes are now kept apart,
and each names itself: torch seen in an owned step is a VIOLATION; a step that should run here
and did not is a BROKEN HARNESS; a silent detector control is UNPROVEN. Which steps may be
excused is not a judgement made at verdict time but a declaration each case carries - the two
Metal rows say `"darwin"`, and are excused on `linux` and **nowhere else**, so the same unrun
row read on a Mac turns the table red.

The exit code had the identical defect and was fixed with it: `failures` counted the unrun
Metal rows, so the tool returned 1 on every CUDA box no matter what it found. It now returns
the verdict.

**The rule**: when an instrument can report "yes", "no" and "I could not look", never let two
of those three share a branch. And the excuse for not looking belongs to the CASE, declared
in advance, never to the verdict that would rather be green.

Both defects survived because the verdict lived inside `main()`, below eight subprocess
launches - nothing could reach it without fifteen minutes of card time, so nothing ever did.
It is now `build_report(rows, platform)`, pure, and the injections above run in 0.03 s.

### 71 - a test that chose its card from NVML and then allocated with CUDA

`tests/unit/kernels/test_prefill_determinism.py` proves the prefill route on BOTH memory
classes: chunked inside the 16G window, plain math on a 32G card. To do that it has to find a
card of each class, and it asked `nvidia-smi`.

`CUDA_VISIBLE_DEVICES` is a CUDA-RUNTIME mask. It renumbers ordinals for everything that goes
through libcuda - every allocation the test then makes. `nvidia-smi` answers from NVML, which
sits outside that mask and always reports the whole board. On this rack the 32G cards are
physical 2 and 3, so under `CUDA_VISIBLE_DEVICES=0` the helper returned `big=2`, the test
declined to skip, and `_route_spy` asked for `cuda:2` on a process that owns exactly one
ordinal. The suite went red at `DeviceAllocator.set_device(2)`.

**It is not an error that reads as an error.** It is a WRONG ANSWER, because `2` is a valid
integer in both namespaces and merely names different cards in each. Had the rack's classes
been laid out the other way round the same helper would have returned a plausible ordinal, the
test would have passed, and it would have proven the 32G route using a 16G card.

Found on 2026-09-17 while checking that the launcher change (f941b9a6) had not regressed
anything - so the cost was not only the red, it was a red sitting in the one suite being read
as the verdict on an unrelated fix. That is the second time in one day that an always-red
signal had to be cleared before a real question could be asked (see 70).

**The rule**: decide in the namespace you are going to act in. A device index that will be
handed to an allocator comes from the allocator - `DeviceAllocator.visible_device_memory()`,
added for this and used by `most_free_device`'s caller path, whose inline copy of the same
ctypes walk it replaces. NVML is the right authority for what the RACK has and the wrong one
for what THIS PROCESS may touch.

Seen red on the injection that restores the `nvidia-smi` helper: six of the seven new cells
turn, and the original `test_32g_pow2_window_keeps_prefix_route_on_device` failure reproduces
under the pin.

### 72 - the machine's own profile, written by a process that could see a third of it

`config/hardware/default.yml` is the MACHINE's hardware profile. It is not decoration: a process
with no `CUDA_VISIBLE_DEVICES` reads it as its profile, and it is the fallback when detection is
unavailable. The battery is such a process.

On 2026-09-17 it read:

    # Hardware Profile: 2 x Tesla V100-SXM2-16GB
    total_gpus: 2
    total_vram_gb: 32.0

on a rack of two 16 GB and two 32 GB cards - 96 GB, of which 64 GB and both large cards were
absent. Written 09-16 12:37 by a run pinned to `CUDA_VISIBLE_DEVICES=0,1`. Every unmasked run
since had been planning against a machine two thirds smaller than the one under it, and the
battery re-run this block is working toward would have done the same.

The branch that writes the shared file is only reached by a process that HAS a mask set. Its only
writers are, by construction, the ones most likely to be partial. The guard was:

```python
if tag != "cpu":
```

: which is the 2026-09-13 incident, fixed by name: a process seeing NO card had turned the rack
into a CPU host for every reader of the shared file. **The instance was named, the class was
not**, so every partial view that was not zero-card kept the pen, and the same failure returned
three days later one step up: not zero of four, but two of four.

**The rule**: a file that describes the machine may only be written by a process that can see the
machine. `_describes_the_whole_machine()` compares the detection against NVML's count - and
"unknowable" counts as "no", because the shared file is read by processes that cannot check it,
so a writer proves the right rather than assuming it.

This is the converse of **71**, and the two make one rule: **NVML is the authority for what the
RACK has; the CUDA runtime is the authority for what THIS PROCESS may touch.** 71 was code asking
NVML a process-scoped question. 72 is code letting a process-scoped answer overwrite a rack-scoped
file. Both were found in one morning, both by asking what a green or a red actually stood on.

An existing test pinned the old behaviour - `the human-facing default.yml mirrors the latest
detection` - and it was rewritten rather than deleted, because the file's OTHER role (the profile
an unmasked process reads) is the load-bearing one and the two cannot both hold. The same test
also learned to state its host: it compared against the real rig's card count, so it would have
passed or failed by how many GPUs the developer's box happened to have. Seen red on the injection
that restores `tag != "cpu"`.

### 73 - a chain that finished its work and could not say so

`tools/certified_checkpoint.py` holds its producers and exits when the last is gone - its own
header says "so a chain can wait on IT". `reproof_t38_v2.sh` passed `--producer-pid $$`: the chain
named ITSELF as the producer, then ran `wait` over its job table, which contained the checkpointer.
The chain waited for the checkpointer; the checkpointer waited for the chain.

All four certifiers succeeded - card 3 rc=0 at 02:53 and card 1 rc=0 at 02:57, card 2 rc=0 at
04:13, 4172 and 5942 shapes proven - and `== reproof t38 done` was **never written**. The pair sat
there for the eight hours after the work was complete, logging `nothing to commit` every ten
minutes.

This is register **55** from the other side. 55 was a waiter starving because its producer had
DIED without writing the marker; this is a waiter starving because its producer had SUCCEEDED and
could not write it. From outside the two are one symptom - the marker is absent - and the contract
is the marker, so a chain that cannot write its own is indistinguishable from one that failed.

Two further costs, both paid today: the watcher on those two pids fired `== TRUE END of the triton
3.8.0 re-proof 11:47:00` the moment I stopped them, dating the pass seven hours after it ended (a
correction is written beside it, and the pass ended at **04:13**); and the deadlocked pair was
still polling git every ten minutes with a battery chained to start on a quiet rig.

**The rule**: the producers are the processes doing the WORK, never the shell that schedules them.
`refuse_a_producer_that_will_wait_for_us()` refuses at entry when `--producer-pid` names the
checkpointer's own parent, prints the command that satisfies it, and leaves one opening that reads
as deliberate - `--allow-parent-as-producer`, for a shell that launches it and exits without
waiting, which is a legitimate caller.

Seen red on two injections: unwiring the door from `main()` turns **only** the cell that runs the
tool for real from a shell naming itself (register 17 - a helper whose every unit test passes can
still have no seam), and blinding the helper turns five.

### 74 - a skip guard evaluated at collection, answering about a moment that had not happened

`tests/unit/kernels/test_a_flat_kernel_beyond_two_billion_elements.py` and
`test_a_gemm_beyond_two_billion_elements.py` are the two cells that prove the int32 offset
promotion of register 58/59 - a GEMM and a flat kernel addressing past 2^31 elements. Both
carried a guard of the form:

    @pytest.mark.skipif(_cuda_free_bytes() < 10 * 2 ** 30, reason="needs >= 10 GB free")

The merge gate of 2026-09-18 ran the unit suite on a 16 GB card and returned **2 failed, 2229
passed**. Both failures were these two cells, both at `NBXTensor.empty` for 4 505 600 000 bytes.
Read as a kernel regression on the branch under test, they would have blocked the merge.

The guard was wrong in **both** of its terms, and each alone was enough.

**The moment.** `_cuda_free_bytes()` is a DECORATOR ARGUMENT: it runs at collection, before any
test in the session has allocated anything. It measured an empty card and answered a question
about a moment forty minutes in the future. A guard that asks at import time can only ever
describe the card the suite *started* on.

**The number.** The flat cell holds three fp16 tensors of 2 252 800 000 elements at its peak -
13.5 GB - behind a threshold of 10. Its own docstring said "a 32 GB card" while its guard said
10 GB, and nothing made the two agree. The threshold is now computed from `ROWS`, `COLS` and the
count of live tensors, so it cannot drift away from the shapes it is about.

**And underneath, a third thing, which is why the first fix was not enough.** With the guard
corrected to run inside the test, the GEMM cell then *skipped* - "5.3 GB needed, 2.9 GB free" -
because the flat cell that ran before it had released its tensors into the allocator's free-list
pool, which is on by default. `cudaMemGetInfo` reports what the DRIVER holds, so parked blocks
read as unavailable although the allocator would serve them instantly. Measured on one 16 GB
card, same two tensors dropped:

| | driver-reported free after the drop |
|---|---|
| `NBX_ALLOC_POOL=1` (default) | **7.07 GB** |
| `NBX_ALLOC_POOL=0` | **15.47 GB** |

Not a leak - the caching allocator doing its job. But a cell that always skips proves exactly as
much as a cell that always passes, so the fix would have traded a false red for a silent hole.
The guard now calls `DeviceAllocator.empty_cache_pool()` before it measures, which both makes the
figure true and is the right thing to do before a multi-gigabyte allocation.

**After the fix, on the SAME 16 GB card that produced the two failures: 2 passed in 112 s.**

The shape, and it is not confined to memory: **a precondition is checked at the moment it is
needed, never at the moment the file is read.** Anything evaluated in a decorator argument - free
memory, a device count, a file's presence, a clock - describes collection time and is stated as
though it described the test. And when the quantity is owned by a cache, the driver is the wrong
authority to ask.

### 75 - the shape that makes a finalizer bug invisible, and a gate of mine that was green against it

Found while measuring something else: every teardown of a process that had used
`NBXTensor` printed two of these.

    Exception ignored in: <function NBXTensor.__del__>
      File "nbx_tensor.py", line 1461, in free_cuda
      File "nbx_tensor.py", line 1807, in _range_del
    ImportError: sys.meta_path is None, Python is likely shutting down

Three `DeviceAllocator` range helpers carried a function-level `import bisect`, and they
run on the finalizer path. At interpreter shutdown the import machinery is gone, so the
import raises - **after** `cudaFree` has already been called, aborting the accounting that
follows it. Harmless for the memory; not harmless as a signal, because `free_cuda`
deliberately PRINTS rather than raises when `cudaFree` returns non-zero, and that print is
the site where an asynchronous fault from an earlier kernel becomes visible. Two ignored
tracebacks per teardown are how a real `[NBX-CUDA-ERROR]` gets scrolled past.

The entry is not the bug. **The entry is the test I wrote for it, which passed against the
un-fixed code.**

Its child process held a tensor at MODULE scope and let the interpreter tear down. That
seemed like the obvious way to make a finalizer run late. It is not: a module-scope tensor
is finalised while the import machinery still stands, and nothing fires. The cell was green
in both directions and I nearly landed it.

What reproduces it is a tensor **and its materialised transpose**, created and dropped
INSIDE a function - the strided-copy path leaves finalizers that run late enough. 256x256
is enough; the fault is in the import, not the size.

And the injection has a second trap, which cost the run in between. Restoring ONE of the
three local imports does not turn it red: the module-level `import bisect` added by the fix
keeps `bisect` in `sys.modules`, so a local `import bisect` resolves from the cache and
never reaches `meta_path`. Only restoring **all four** edits - dropping the module-level
import and putting all three local ones back - is the pre-fix state, and that is red: four
lines of `Exception ignored` / `sys.meta_path is None`.

Two rules, and the second is the one worth carrying:

* **The shape is part of the test** (register 62's rule, met again in a new place): the
  choice of *how* the object dies decided whether the cell could see anything at all.
* **An injection must restore the whole of the old state, not the line the diff is about.**
  A partial revert that leaves the fix's side effects in place tests the fix against
  itself. The green it produces is indistinguishable from a passing gate.

### 76 - a test module that broke the eleven after it, each of which passed alone

Mine, made and found the same day. A cell added this morning asked whether a CUDA device
exists, at module scope, the ordinary way:

    ctypes.CDLL("libcudart.so")           # then cudaGetDeviceCount

Its file name sorts first in `tests/unit/kernels`, so this ran before any other module in
the session imported torch. The bare SONAME resolves `libcudart.so.12` to the SYSTEM
runtime; torch's `libc10_cuda.so` is then linked against that copy instead of the newer one
torch ships, and every later module that imports torch dies at import:

    ImportError: .../torch/lib/libc10_cuda.so: undefined symbol:
    cudaGetDriverEntryPointByVersion, version libcudart.so.12

| | tests collected | errors |
|---|---|---|
| `29cc76c3`, before the file | **1084** | 0 |
| with the file | **859** | **11** |
| after the fix | **1096** | 0 |

**Every one of the eleven passes when run alone.** That is the whole shape: the damage is
done by an earlier module and lands on later ones, so the failing files are innocent and
bisecting them teaches nothing. It was found only because a directory run was compared
against the same directory at an earlier commit - and it would otherwise have surfaced as
eleven new failures in the next merge gate, on a day when a merge gate's two reds had
already turned out to be a guard defect rather than a regression.

The fix is to ask torch, which is already loaded by these tests, instead of opening a second
CUDA runtime in the process. Applied to both cells that did it, not only the one that fired:
the second was harmless purely because of where its name sorts, which is not a property to
rely on.

Two rules:

* **A test module's import-time side effects are part of the suite, not part of the test.**
  Anything a module does at import - loading a shared library, initialising a runtime,
  setting an environment variable, opening a device - happens to every module after it.
* **When a suite develops errors, compare the DIRECTORY against an earlier commit before
  reading the individual failures.** Eleven tracebacks all pointed at torch and none of them
  pointed at the cause.

### 77 - a suite that never started, reporting success through a pipe

`pytest tests/unit/ -q --timeout=300 2>&1 | tail -25` came back with
`[exited with code 0]` and twenty-five lines of output. The suite had not run a
single test. `--timeout` belongs to `pytest-timeout`, which is not installed here,
so pytest refused at argument parsing:

```
ERROR: usage: __main__.py [options] [file_or_dir] [...]
__main__.py: error: unrecognized arguments: --timeout=300
```

and exited 4. **The zero came from `tail`.** A shell pipeline reports the exit
status of its LAST command, and `tail` succeeds at reading a stream of error text
exactly as it succeeds at reading a stream of dots.

This was caught only because the output was read rather than the status - the
error text was the visible part, and the `exited with code 0` line sat directly
underneath it. Read the other way round, "0" is the whole answer, and a
shared-infra change to `core/prism/profiler.py` and `core/prism/solver.py` would
have been committed under a suite that never collected.

The family is the one this register opens with: a result produced by a path that
was skipped. Entry 30's rule was *test the artefact, never the commentary about
it*; here the artefact is the test run and the commentary is a pipeline's exit
status, which describes the last program in the pipe and nothing before it.

Two rules:

* **Capture a gate's exit status from the gate, not from the pipeline.** Redirect
  to a file and read `$?` immediately (`pytest ... > out.txt 2>&1; rc=$?`), or set
  `pipefail`. A status read after a pipe is a statement about `tail`.
* **A green needs a COUNT, not a status.** `2280 passed` is evidence that tests
  ran; `rc=0` is compatible with zero tests collected, with a suite that errored at
  startup, and with the run being killed before it began. Quote the count in any
  report, and if there is no count there is no result.

The same shape hides behind `&&` chains ending in a formatter, `| head` on a build
log, and any `set -e` script whose final command is a printer.

### 78 - a battery labelled with the stack under test, whose every model ran on the other stack

**Where.** `tests/regression/conftest.py::pytest_configure`, this rack, 2026-09-17 (the
"battery candidate stack t38", flightrec `20260917_041647`) and again 2026-09-20 14:17
(`20260920_141742_battery-candidate-stack-62219dac`, killed at 14:33 once seen).

**What was believed.** `5 failed, 79 passed` on 09-17 was read as the candidate stack -
torch 2.14.0+cu126, Triton 3.8.0 - running the model zoo, and the switch case was built on
it ("the candidate stack runs the V100s: 79 passed").

**What was measured.** `ps` during the 09-20 run: the pytest process was the candidate's
interpreter; its child was `~/ml/venv/bin/python -u -m neurobrix run ...` - the
PRODUCTION interpreter, torch 2.5.1+cu121, Triton 3.6.0. `_runtime_python()` returns
`NEUROBRIX_PYTHON` or `sys.executable`; the conftest hook, written so a system-python pytest
would find a working venv, sets `NEUROBRIX_PYTHON = $VIRTUAL_ENV/bin/python` whenever that
variable is exported and the venv imports `neurobrix` - and every shell on this machine
exports the production venv from `.bashrc`. `test_serve_warm.py` spawns `sys.executable`
directly, so ITS cells did run on the candidate - and those were the three reds
(`vlm/multimodal/image-compiled`). The one file that measured the candidate was red; the one
that was green measured production.

**Why the gate looked green.** Nothing in the record names the interpreter a model ran
under. The label was written by the launcher from the pytest interpreter; the runs chose
another; the two agree in every line the log keeps.

**The rule.** *A measurement's label is written from the process that does the measuring,
not from the one that launches it.* A battery that spawns engines records, per run, the
interpreter path AND its stack versions, and the launcher refuses when they differ from
what the label says. Here: `NEUROBRIX_PYTHON` is exported explicitly, `VIRTUAL_ENV` is
cleared, the door prints `sys.executable torch triton` from the interpreter that will run,
and a census of `ps` during the run lists every interpreter that ran a model; a battery
whose census names two interpreters has measured nothing attributable.

**Consequence for the switch case.** No green battery of the candidate stack exists as of
14:35 UTC on 2026-09-20; the case's "79 passed" column is withdrawn.

### 79 - three guards and a debt that outlived their premise by seventeen days

**Where.** `tests/regression/test_serve_warm.py` (module guard, `e5efd52c`, 2026-08-27),
`tests/regression/test_upscale_offbuild.py` (the same guard ported, 2026-08-29),
`tests/regression/warm_cell_runner.py` (the comment), and `DETTE.md`
D-AUTODETECT-VISIBLE-MASK (filed 2026-08-26, fourth facet 2026-09-01).

**What was believed.** "Autodetect is blind to CUDA_VISIBLE_DEVICES": a masked run plans
against the whole machine and dies on "invalid device ordinal", so every suite that shells
out to the engine must skip under a mask, and a masked engine is broken for a user in a
container. Repeated by this session on 2026-09-20 14:5x as a fact about the engine.

**What was measured, 2026-09-20 (`nbx/campaigns/2026_09_20_mask_guard/`).**

| tree | mask | detected | placed | result |
|---|---|---|---|---|
| `e5171538` (the commit before the guard) | 1 | auto-4xv100-16gb-96.0g | cuda:2 | `CUDA error: invalid device ordinal` |
| `e5171538` | 0,2 with DeepSeek-Coder-V2-Lite (spans cards) | the whole machine | pipeline_parallel → cuda:2 | invalid device ordinal |
| main `1786c22c` | 1 | auto-v100-16gb-16g | cuda:0 | rc=0, real-esrgan-x4 and TinyLlama |
| main | 2 (a 32 GB card as ordinal 0) | auto-v100-32gb-32g | cuda:0 | rc=0 - the fourth facet: the budget reads the masked card's own memory |
| main | 0,2 with DeepSeek-Coder-V2-Lite | auto-2xv100-16gb-48.0g | component_placement cuda:0 + cuda:1, 33 238 MB planned | rc=0 |

Red seen on the tree the guard was written against; green on main for every facet the debt
named. The repair is `_apply_visible_filter` (`7a307287`, 2026-09-03: the visible set is
re-indexed the way CUDA renumbers it) and the profile keyed by the visible set (`4d2d1a2f`,
2026-09-05); `_describes_the_whole_machine` keeps a masked process from writing the shared
`default.yml`. Nothing re-measured the guards after either landed, and four modules kept
skipping on a sentence.

**The rule.** *A guard that names a debt is re-measured when the debt's fix lands, by the
same cell that made it red.* A skip is a claim about the engine; once the engine moves, the
claim is either re-proven or removed. Entry 78's other half again: a sentence inherited from
a run, kept after the run stopped being true.

### 80 - a conv whose output is small, whose input is not, and a channel term the 09-14 promotion never reached

**Where.** `src/neurobrix/kernels/ops/conv2d.py` (`inf_offset = c + tl.arange(0, BLOCK_SIZE_INF)`,
int32, multiplied by `input_in_feat_stride`), the same form in `conv1d.py`; the band-streaming
predicate `_conv2d_should_band_stream` (output bytes only).

**What was believed.** Register 58/59 (2026-09-14) widened every offset a kernel derives from a
program id, 129 flat-indexed kernels, and a boundary test crosses 2^31 for three of them. A conv
was covered "by construction": its program-id offsets are int64, and any conv large enough to
cross 2^31 is band-streamed by the wrapper.

**What was measured, 2026-09-20 (`nbx/campaigns/2026_09_20_ladder/`).** The ladder law, once
the plan read the card's live memory, handed the 8x upscaler a 9.6 GB tile at 1536² (rung 24576).
Four runs of four died with `cudaMemcpy failed rc=700`; `--mode triton-sequential` with
`CUDA_LAUNCH_BLOCKING=1` pinned the launch: `conv2d_forward_kernel` at 1×64×6344×6344 → 3
channels - the network's LAST conv. Its output (3 channels, 241 MB) is far under the 4 GiB
band-streaming threshold, so it ran whole; its INPUT is 2 576 000 000 elements, and the
input-channel offset term - a loop-derived int32 arange times a 40 247 936-element channel plane -
wraps past channel 53. The 64 → 64 convs at the same tile were saved by band-streaming (bands of
2 115 rows), which is why the fault sat at the one conv the predicate does not see.

**The gate, seen failing.** `tests/unit/kernels/test_a_conv_input_beyond_two_billion_elements.py`:
64 channels of 6000² fp16 (2 304 000 000 elements), channels 60–63 (entirely past 2^31) hold 2.0,
the rest 1.0, a 3×3 mean kernel; interior output must read 1.0625. RED on the kernel as it stood
(CUDA 700 at the first checked call), GREEN after widening the channel offset to int64 in both
convs; the 56 existing conv cells still pass. (The expected value was first written as 1.125 -
an arithmetic slip caught by the green run's own figure.)

**The lesson, in one line.** A predicate on the output's size is not a guard on the input's
index; every loop-derived offset that multiplies a plane is 64-bit, not only the ones born from a
program id.

### 81 - a census test green with its only seam removed, because the shadow recorded on a second path

**Where.** `tests/unit/kernels/test_the_census_shadow_records_the_launchers_key.py`, 2026-09-21,
v100-rack, main (the census's first hour).

**What it did.** The test drove one matmul through the census shadow and asserted the key
record held its key. It passed. The record seam under test - the `record` call in
`_configs.run_with_notice`, the only writer a LIVE run has - was then commented out as the
injection, and the test STILL PASSED: the shadow's own replacement of `Autotuner.run` recorded
the key on its way to skipping the launch, so the cell proved the shadow's recorder, never the
launcher's seam, and would have stayed green with the live path blind.

**What would it have done if the code were wrong?** Passed - the exact question this register
exists to ask, asked one injection late.

**The fix.** One recorder: the shadow keeps `run_with_notice` in place and puts `shadow_run`
behind it, so the seam is the single door for the live record and the shadow alike; with the
seam injected out the cell reads `the shadow formed no key: the record seam is gone` (red),
green restored. A third cell pins that the default path installs no shadow.

**The lesson, in one line.** A test of a seam must run through the seam and nothing that can
answer in its place; the injection that proves it is the first thing to run, not the last.

### 82 - the generator identity that did not see the out-of-tree backend move

**Where.** `generator_identity` (the replay/compile identity of a generated kernel), the Mac
(Apple, Metal), 2026-09-21; the finding is the Mac's, written in full in its owed-proofs entry;
numbered here so both machines cite one number.

**What it did.** The identity that names a compiled kernel carried nothing of the out-of-tree
backend that compiled it. Moving `triton-ext` changed the compiled Metal kernels while the
identity stayed put, so a cache keyed on it served kernels compiled by another backend as if
nothing had changed. Beneath it, the backend name was resolved inside a bare `except` whose
silent default was `"cuda"` - on a Metal machine, a wrong answer that read as an answer.

**What would it have done if the code were wrong?** Served a stale kernel under an unchanged
identity, and named the wrong backend without a word.

**The fix (the Mac's).** `generator_identity` now carries the out-of-tree backend's own hash
through Triton's `backend.hash()`, so a moved or rebuilt backend changes the identity; the bare
`except` is gone and a backend that cannot be named is an error, never `"cuda"`.

**The lesson, in one line.** An identity that leaves out one of the things that can change the
artefact is not an identity; a default behind a bare `except` is the wrong answer that never
raises.

### 83 - the damage check that looked where the damage was not

**Where.** This rack (Dell, v100-rack), 2026-09-22, during the catalogue census relaunch.

**What it did.** A `git merge` escaped into the live working tree for about thirty seconds
because a compound command chained a `cd` into a worktree that had failed to be created with
`;` instead of `&&`: the `cd` failed, the shell carried on, and the merge ran where it stood.
`kernels/census.py` held conflict markers for that half minute while twenty-four census
shadows were spawning. The merge was aborted and the tree verified clean, and then a check
was run for the damage - `grep -l "SyntaxError\|<<<<<<<" <dir>/census_runs/*.log` inside a
loop whose working directory had already been reset - which printed nothing. That nothing was
read as "no shadow saw the conflicted file", and the census was left to run and reported as
sound.

It was not sound. The census's own merged report named the casualties an hour later: six
models - `whisper-large-v3-turbo`, `orpheus-3b-0.1-ft-snac`, `real-esrgan-x2/x4/x8`,
`TinyLlama-1.1B-Chat-v1.0` - every one of them `SyntaxError: invalid syntax` at
`census.py:397`, `missing from a census that was about to feed certification on four cards.

**What would it have done if the code were wrong?** Printed nothing, exactly as it did when
the code WAS wrong - the check could not distinguish "no damage" from "no files read".

**The fix.** The fates a census reports are now DERIVED from the merged per-model statuses
rather than unioned from the parts (`merge_parts.py`), so a model re-censused after a fix
stops being reported as failed; the six were re-censused into their own part and merged. The
check itself is the lesson: a search that can return empty for two different reasons must
prove it read something - count the files it opened, or assert a known-present line - before
its silence is allowed to mean anything.

**The lesson, in one line.** A search that finds nothing has told you nothing until you know
it looked; and a compound command joined by `;` runs its tail wherever the head left it.

### 84 - the ladder sweep that read 0.0 % because every size was its own representative

**Where.** `tools/bucket_loss.py --evaluate`, this rack, 2026-09-22, while deciding the
autotune ladder's tail above 8 192.

**What it did.** The evaluator serves each swept size the configuration proven at its bucket's
REPRESENTATIVE, and the representative is the largest MEASURED size in that bucket. Choose the
sizes so that each lands in a bucket of its own - which is what a natural list of round
numbers does, and what the first sweeps did - and every size is its own representative, served
its own configuration, at a loss of exactly 0.0 %. The ladder under test never enters the
arithmetic. Two sweeps reported `median 0.0 %, max 0.0 %` and a third `0.0 % / 0.2 %`, and a
quarter-octave tail was landed on them. Measuring the same rows with three sizes inside each
bucket, its top among them, read **5.2 %** at the bucket just above the knee.

**What would it have done if the code were wrong?** Printed 0.0 % for every candidate ladder,
including one with a single bucket covering the whole range - it cannot tell a good ladder from
an absurd one, because it is not comparing them.

**The fix.** The arrangement is part of the measurement: a ladder is evaluated only by sizes
that SHARE its buckets, with each bucket's top among them, and a bucket carrying one size is
reported as carrying one size. The rows that shipped were re-measured that way (0.0 % median,
1.6 % max) and the commit that adopted the earlier ones was corrected in the same breath. A
`profile` ladder now reads the engine's own `bucket_of` so the tool cannot drift from what
ships, and `--evaluate` binds and NAMES its hardware profile, because `bucket_of` answers
EXACT when no profile is bound - an evaluation behind a door would report every ladder as
costless for a second, different reason.

**The lesson, in one line.** A comparison that hands each candidate its own answer key is not
a comparison; when a measurement can return the ideal number by construction, the arrangement
that avoids it is the measurement.

### 85 - three hooks that read an environment variable nothing sets, and never ran a line

**Where.** `.agent-config/hooks/audio-tracker-update.sh`, `neurotax-key-guard.sh`,
`neurotax-new-model-check.sh`, this rack, found 2026-09-22 while rebuilding the assistant
configuration. Present since `?` - the first is dated in its own header to the audio workstream.

**What they did.** Each opened with `TOOL_NAME="$TOOL_NAME"` and then
`if [ "$TOOL_NAME" != "Bash" ]; then exit 0; fi`. The harness passes a hook its input as a
single JSON document **on stdin** and sets no such variable, so the expansion was the empty
string, the test was always true, and all three exited at their first branch on every
invocation they ever received. `neurotax-new-model-check.sh` was additionally registered
twice, which doubled nothing.

**What would they have done if the code were wrong?** Exactly what they did when it was
right: nothing, silently, with exit 0. There is no output either way - the failure and the
quiet success are the same observation.

**The fix.** Rewritten on stdin as `track-neurotax.sh` and `track-video-models.sh`, sharing a
`lib.sh` that parses the JSON once. The originals are kept under `hooks/retired/` with the
reason, for one cycle.

**The lesson, in one line.** A gate whose FIRST test is a no-op is indistinguishable from a
gate that never fires - read the contract for how input arrives before believing any hook,
and make one of its branches produce an observable.

### 86 - five guards that exited 2 from the wrong event, and could only report

**Where.** `.agent-config/hooks/{no-cache-hacks,no-silent-fallback,confidentiality,<seq-len>,
runtime}-guard.sh`, this rack, found 2026-09-22. Since `?`.

**What they did.** Every one of them ends `exit 2  # Block the edit`, and their headers say
`BLOCKS`. All were wired as **PostToolUse**. Only **PreToolUse** honours a block: at
PostToolUse the write has already landed, and exit 2 merely hands stderr back as a note. For
months the cache guard, the silent-fallback guard and the confidentiality guard were reporting
a violation that had already reached the disk, in the tone of a refusal.
`no-silent-fallback-guard.sh` was worse: never registered in any settings file at all, so even
its note went nowhere.

Two of them could not simply be moved, either: `runtime-guard.sh` and the confidentiality
guard read the file FROM DISK, which at PreToolUse still holds the version before the change -
moved as written they would have passed every edit they exist to refuse.

**What would they have done if the code were wrong?** Printed the same message at the same
moment. The only difference between the working and the broken version is whether the file on
disk changed, which nothing in the hook's own output reveals.

**The fix.** Re-shaped as `guard-*.sh` on **PreToolUse**, reading the text the call is about to
write (`tool_input.new_string` / `content`) rather than the file. `runtime-guard.sh` stays a
PostToolUse tracker - it genuinely needs the file on disk - and now says so in its header
instead of claiming to block. Each was fired against a deliberate injection before being
wired; two were red on the first try, including one that missed `except Exception: pass` as a
file's last line because `$(…)` had stripped the newline its pattern anchored on.

**The lesson, in one line.** `exit 2` is not a refusal on its own - the EVENT decides whether
anything can still be refused; and a guard moved earlier in time must be re-pointed at the
thing that exists at that time.

### 87 - a guard that refused the file describing it, and then its own repair

**Where.** `.agent-config/hooks/guard-composite-kill.sh`, this rack, 2026-09-22, within an hour of
being written.

**What it did.** It matched the pattern-kill spelling anywhere in the command string. A
heredoc writing the documentation that NAMES the forbidden pattern therefore looked like an
invocation, and the guard refused it. Then - the sharper half - it refused the very Bash
command that would have replaced the broken script, so the repair had to be made with a
different tool. A guard that cannot tell a mention from an invocation makes its own doctrine
unwritable.

**What would it have done if the code were wrong?** Blocked more, not less - which is why this
one was caught immediately and the other direction never is. The opposite error, a guard too
narrow to fire, is silent forever.

**The fix.** The command is split into segments and only a segment's FIRST word is read as an
invocation, stepping past `sudo`, `env`, `setsid`, `nohup`, `time` and `xargs`. Ten cases,
five refused and five passed, including a heredoc that describes the pattern and a `grep` for
it in the docs.

**The lesson, in one line.** A textual guard over commands must distinguish use from mention,
or the first thing it blocks is the documentation of the rule it enforces - and possibly its
own fix.

### 88 - the census's frozen-dimension check reported `[]` for a model whose spatial dims are frozen

**Where.** `tools/certified_census.py::frozen_dims`, this rack, 2026-09-22, found while
chasing why mochi-1-preview's judged run dies for lack of memory. Present since the check was
written.

**What it did.** `where_the_symbol_chain_breaks.py` classifies a break by how the literal
relates to the symbol's build-time value - `v`, `v*2`, `v*4`, `v//2`, … - and `frozen_dims`
reported only `relation == "v"`. A dimension frozen downstream of an upsample or a reshape
breaks on a MULTIPLE of the build-time value, never on the value itself, so it produced no row at
all: the census printed `frozen: []`, `status: ok`, and harvested the model as if inspected.

mochi's VAE breaks `height` and `width` at `aten._unsafe_view::1` on `v*2` - 28 from a build-time value
of 14, 44 from 22. 180 of its 353 five-dimensional activation tensors then carry CONCRETE
spatial dims.

**What would it have done if the code were wrong?** Printed `frozen: []` - which is what it
printed when the code WAS wrong. The check's healthy output and its blind output are the same
string, and 20 of the 59 containers in this cache produced it.

**What the silence cost, arithmetic rather than opinion.** The profiler sizes `aten.silu::26`
at `[1, 256, 84, 56, 88]` = 0.20 GiB. The run allocates `[1, 128, 84, 480, 848]`, and
`1*128*84*480*848*2 == 8752988160` - exactly the byte count the allocator refused. A **40x**
under-estimate, so Prism accepted a plan that cannot run and the engine died for memory in a
VAE its estimator called comfortable. Three sessions read that failure as a Prism defect, a
lifecycle defect and a tiling defect in turn; it was none of them.

**The fix.** The derived-relation row is now REPORTED and carried as `adjudicated: False`,
and the census prints `UNADJUDICATED: N derived-relation break(s)` beside the model. The
tool's caution is kept - an architecture constant can coincide with an arithmetic of the
symbol, and a graph alone cannot tell them apart - so it is a question, not a verdict: `?`
rather than a plausible reconstruction. A rebuild is still queued only by an adjudicated row,
because 20 of 59 containers must not all stop at once on a question nobody has answered.

**The lesson, in one line.** A classifier that reports one of its own classes and silently
drops the rest has an empty answer and a healthy answer that look identical - enumerate what
a check does NOT report, and print the count even when you cannot judge it.
### 89 - three cells whose subject is decided by a file that differs on every machine

**Where.** `tests/unit/prism/test_the_census_imposes_a_rung_and_reads_no_ambient.py`, all
three cells, from the file's birth (metal-first-light `8584a4bb`).

**The shape.** The helper reads `load_profile("default")` - and `default.yml` is
**gitignored**, generated per machine by hardware detection. The cell's own comment says
`# apple, unified`, which is true where it was written and false here: on this rack
`default.yml` carries four V100s, 2x16 GB and 2x32 GB. The helper then sets
`profile.devices[0].unified_memory = True` and reads `_prepare_devices(profile)[0]`, but
`_prepare_devices` ends with `devices.sort(key=lambda d: (-d.capacity_mb, d.device_string))`,
so index 0 of the RESULT is the largest card, not the device just modified. On one device
the sort is a no-op and the two indices agree; on four they do not, and the cells measured
**`cuda:2`, a 32 GB DISCRETE card**, whose budget is 32 462 MB whatever the host reads.

**What would they have done if the code were wrong?** On THIS rack, two of the three pass
regardless: they pin `NBX_PRISM_BUDGET_MB`, which applies to any device, so they were green
about a card unrelated to their subject. The third could never pass here - it asks a
discrete card to move with host pressure, the one thing the memory law says it must not do -
and read `assert 32462.0 < 32462.0` on main and on the merge alike. It cost one bisection as
a merge suspicion before the device strings were printed.

**The engine was never wrong.** On the device the cell had actually made unified: budget
**4 096 MB** at 6 000 MB free, **16 384 MB** at 20 000 MB free - tracking the ambient and
landing on the commercial ladder, exactly `core/prism/memory_budget.py`.

**The fix.** Select by NAME - `by_name[profile.devices[0].get_device_string()]` - and assert
the name is present, so a future sort or rename fails loudly instead of measuring a neighbour.

**The lesson, in one line.** A cell whose SUBJECT comes out of a gitignored, per-machine file
is a different cell on every machine - 8 of this repo's 35 hardware profiles are ignored, and
the same fact killed a frozen-worktree run an hour earlier in the same session; name the shape
you need and build it, never inherit it from the room. (Second, smaller: mutating a collection
by index and reading the result by index asserts that the call between them preserves order -
write that assertion down, or select by name.)

### 90 - a door that watches the command line cannot see a library that computes where it writes

**Where.** `.agent-config/hooks/guard-cache-hacks.sh`, the blocking hook that refuses writes to the
shared container cache, against `src/neurobrix/nbx/cache.py:extract()`.

**The shape.** The hook inspects a SHELL COMMAND and refuses it when the command names the
cache path. `NBXContainer.load()` takes a path to a `.nbx`, and `extract()` then resolves the
DESTINATION itself - `cache_dir / <the .nbx's parent directory name>`. No argument on the
command line names the cache, so there is nothing for the hook to match.

**What it cost, 2026-09-22 17:44.** A call made to GATE a freshly built container's symbolic
dims printed

    [Cache] Extracting model.nbx -> ~/.neurobrix/<cache>/mochi-1-preview
    [Cache] Done: 43 files, 41.05GB extracted

and replaced the canonical `mochi-1-preview` - the census's own source of truth - with a new
build. The command that did it named only a path under `nbx/builds/`. Both states survived as
files (`models/video/mochi-1-preview/model.nbx`, 2026-07-07, and the new build), so nothing
was lost; nothing REFUSED, which is the entry.

**What would the hook have done if the code were wrong?** Exactly what it did: pass. It is
green on every write of this class and always will be, because the string it looks for is
produced inside the process after the hook has already run. Its healthy output and its blind
output are the same silence.

**How wide it was.** `is_cached()` returns False whenever `.cache_meta.json` is missing, and
only **2 of the 59** containers in this cache carry one. So for 57 of them any load from a
`.nbx` re-extracted over the installed tree.

**The mirror nobody had named.** The same slot is keyed on the `.nbx`'s PARENT DIRECTORY
NAME, so two builds of one model in different trees always collide. When the cache is NEWER
than the requested file, `is_cached()` is True and the old code returned the cached tree -
a DIFFERENT container under the requested name, with no line printed. That is worse than the
overwrite, and it was reached by the same call.

**The fix, as a door rather than a census.** `extract()` refuses at the LIBRARY seam, above
the cached short-circuit, whenever the cache slot did not come from this `.nbx`: fresh
install allowed, same recorded source allowed, anything else refused - and an ABSENT record
refuses rather than assumes, because absence is the common case here and the least intended
place to overwrite. The opening is named (`NBX_ALLOW_CACHE_REPLACE=1`, or
`allow_replace=True`), and the refusal names the way to READ without replacing
(`NEUROBRIX_CACHE=<scratch>`) - which had to be corrected once, because the first draft
advertised `NEUROBRIX_CACHE_DIR`, a variable that does not exist.

The RUNTIME path is deliberately untouched: `neurobrix run` passes the extracted DIRECTORY
and `ensure_extracted` returns it without calling `extract()`. Measured after the fix: all
59 containers load, 0 refused.

**The lesson, in one line.** A guard that reads the command line only sees the writes whose
destination is written on the command line - put the door where the write happens, in the
library that computes the path, and test it by calling that function rather than by typing a
command.


### 91 - the stimulus-collision guard passed a build it could not have failed

**Where.** the container builder's worker, `_decollide_video_dims.collides()` - the guard that is
supposed to refuse a build stimulus whose values collide with the model's own constants.

**What it passed.** A spatial stimulus of `30,54` on mochi-1-preview's transformer. It printed
that the 5D stimulus dims were de-collided, `[1, 30, 54] -> [10, 30, 54]`, and reported nothing wrong. The
graph step then completed, the container built, and the RUN died:

    Failed at aten.mul::18 (aten::mul): Cannot broadcast (2, 22260, 24, 64) and (11872, 24, 120)

`aten.cos::1::out_0` had been given dims `[4050, 24, {add(s1=10, s3=54), build-time 64}]`. The last
axis is the **head_dim** - an architectural constant - symbolised as `time + width`, because
10 + 54 = 64. At the request's real extents that expression becomes 28 + 106 and the rotary
table stops matching Q/K.

**What would the guard have done if the stimulus were wrong?** Passed - which is what it did.
It checks subset **PRODUCTS** of {b, T, H, W} against `occupied`, checks them for duplicates,
and checks affine forms `(d-1)*k`, `d*k`, `(d+1)*k` for k in (2, 4, 8, 16). It never checks
subset **SUMS**. Meanwhile the symbolisation deliberately MATCHES sums - the "bare-sum
carrier" that single-value matching misses - so one half of the system can create a carrier
the other half never looks for.

**TWO gaps, and closing either alone still misses this case.** `occupied` is built from the
config's literal ints and `b*v`. 64 is `attention_head_dim // 2` = 128 // 2, the rotate_half
split: a DERIVED constant that was never in the set. So adding sums without seeding
`occupied` with derived constants still passes 30,54, because there is nothing there for the
sum to collide with; and seeding derived constants without adding sums also passes, because
the carrier is a sum. (Named by the Mac on reading the first write-up of this, and correct.)

**A THIRD constraint the guard does not apply to an operator's extent.** A spatial stimulus of
`26,27` cleared the collision rule and died at
`shape '[2, -1, 10, 26, 27]' is invalid for input of size 162240`: W must be divisible by
`patch_size`. The nudge search knows this - "nudge in PATCH-SIZE steps so patchified models
keep divisibility" - and the operator-supplied path does not go through it.

**The rule that discriminates, measured in both directions.** With sums added, `occupied`
seeded with {v, b*v, v//2, v//4, v*2}, and the BATCH exempt from sums as it already is from
products:

    T=10 H=30 W=54   (what I built)     -> SUM[64]   correctly refused
    T=10 H=60 W=106  (vendor default)   -> clean     history agrees
    T=10 H=26 W=30                      -> clean, and it built (OK, 11337 ops)

Exempting the batch is not cosmetic: without it the vendor's own default is flagged on
`b + T = 2 + 10 = 12 = in_channels`, rejecting an extent that has always worked.

**NOT YET FIXED, and the entry is filed anyway** - which is the point of filing it. The
change is three lines in `collides()`, but the blast radius needs `occupied` reconstructed
per model from each `hf_snapshots/<model>/<component>/config.json`, because a rule that
over-rejects makes models UNBUILDABLE rather than merely wrong. Filed now because the guard's
green on that build will otherwise read as coverage the next time someone looks.

**The lesson, in one line.** A guard that enumerates one family of arithmetic - products -
while the thing it guards against is built from another - sums - is green by construction on
the whole second family, and its silence is indistinguishable from a clean stimulus.


### 92 - the stability witness proves the regime held, not that the ranking was decided quietly

**Where.** The certifier's stability witness, leaned on by BOTH machines as evidence that a
sweep was trustworthy. Named by the Mac on 2026-09-22 (`298b99cf`) after they quarantined 313
of their own entries; audited here the same day and found to be the larger problem of the two.

**The shape.** The witness times a reference kernel before and after a sweep and compares at
an 8 % tolerance. That is a real measurement and it works - it refused 38 of the Mac's sweeps,
up to 33.6 % drift. But what it proves is that the REGIME did not move much across the sweep.

The content of a certified entry is not the regime. It is the RANKING: which candidate config
won. Contention that changes which config wins WITHOUT moving the witness by 8 % passes it
untouched, and the entry is then a ranking decided on a busy machine, recorded as if decided
on a quiet one.

**What would the witness have done if the host were busy?** Passed, in every case where the
contention was under 8 % - which is most of them. Its green and its blind are the same green.

**The clock lock has the same shape and was leaned on the same way.** This rack locks every
card to 877/1290 and verifies it. That proves the CLOCK held. It says nothing about whether
the card was otherwise idle, and a certification is a timing measurement.

**Audited here, from the entries' own `proof.date` against what else was writing:**

| window | entries | independent model runs active |
|---|---|---|
| 09-16 16:29-23:59 | 7 596 | 29 |
| 09-17 00:00-04:13 | 2 491 | **0** |
| 09-20 18:12-18:42 | 62 | 23 |
| 09-21 19:35-23:58 | 871 | 2 025 |
| 09-22 00:00-06:30 | 1 713 | 3 402 |
| 09-22 06:48-10:19 | 117 | **0** |

**10 242 of 12 851 entries - 79.7 % of this directory - were measured in windows when model
runs were on the rack.** The clean remainder is 2 608.

**One entry is proven contaminated rather than merely suspect, and it is quarantined.**
`baddbmm_kernel.fp16`, key
`(64, 1024, 128, True, False, True, 'fp16', 'fp16', 'fp16', 'uint8')`, certified
2026-09-22T14:10:30 while a mochi render and a Kokoro walk-extent run held cards. Removed
rather than annotated, so `--only-missing` re-does it on a quiet host; the pre-quarantine file
is kept whole at `docs/reference/quarantine/`. It is the uint8 bias key - the one the current
mandate asks to finish.

**What is NOT claimed.** That all 10 242 rankings are wrong. Contention may or may not flip a
winner, and the audit cannot say which entries actually moved; the proxy is "a run log was
written during the window", which proves the rack was busy, not that a given key's sweep
overlapped a given run. The bulk is reported, not quarantined - 10 242 entries is the owner's
decision, not a session's.

**THE COROLLARY, and it is the Mac's, paid for.** Adopting "nothing runs beside a gate" is
not enough: you must MEASURE which of your own tools touch the device. They described
`coverage.py`, `classify_unnamed.py` and `switchover.py` to their owner twice as "no GPU,
safe to run beside certification". Three lines proved otherwise -
`autotune_certify._autotuners()` instantiates the Metal runtime, so those three open the
device. They were policing the discipline with tools that violated it.

Asked of this rack's tools, with the CUDA DRIVER rather than with torch
(`cuDevicePrimaryCtxGetState` on device 0, which answers whether a primary context is live):

    baseline                          False
    import autotune_certify           False
    tools/certified_checkpoint.py     False
    tools/certified_census.py         False
    tools/hub_cache_diff.py           False
    tools/wait_for.py                 False

None of them opens a context, and the census additionally runs behind
`CUDA_VISIBLE_DEVICES=`, which is a door rather than a promise. So the corollary does not
convict anything here - but the measurement is recorded because "we checked and it was clean"
and "we assumed it was clean" are the same sentence until someone runs the probe. Limit,
stated: this tests IMPORT, not execution; a tool that opens a context only when it does work
would pass it.

**The lesson, in one line.** A witness that measures the CONDITION either side of a
measurement does not witness the measurement; when what you record is a choice between
candidates, only a quiet host makes that choice mean anything, and no before/after reading
substitutes for it.

---

### 500 (was 88 - renumbered, see note) - `neurobrix`'s exit status could not express failure, so every gate over it was empty

**2026-09-23, Apple/Metal campaign.** `src/neurobrix/__main__.py` was:

```python
from neurobrix.cli import main
main()
```

`main()` returns what the command returned - and the return value was dropped. Every
`return cmd_xxx(args)` in `cli/__init__.py` was therefore unobservable, and the process exited
0 whatever the command decided.

**What it made vacuous.** `autotune certify` ends with

```python
return 0 if not bad and not summary["failed"] else 1
```

carrying a comment explaining why `unreachable` is deliberately NOT folded into that status -
"a status that cries wolf is a status nobody reads on the day it is right". That reasoning was
correct, was carefully written, and could never be observed by anything.

**How it surfaced.** The batched runner keys its retry logic on the certifier's exit code. The
addmm family printed `"failed": 1` in its own summary while the shell read `rc=0`, so the
runner recorded the family COMPLETE and moved on with a census key uncertified. The campaign
then reported `BATCHED CERTIFY DONE` at 3 057 of 3 106 keys. The runner was not wrong; it was
reading a status that could not be anything but 0.

**Why it is the purest form of the class.** Most entries here are tests that check too little.
This is a *status that cannot go red*. Any CI step, any script, any human running
`neurobrix autotune certify && echo ok` got a green that no defect could have turned.

**Seen failing before it was made to pass.**
`tests/unit/cli/test_exit_code_reaches_the_process.py` patches the command layer to return 3
and asserts the process exits 3 - red on the old `__main__.py`, green on the new. Two further
cells hold the edges the obvious fix would break: 0 and `None` must stay 0, and a non-int
return must not become a status (a bare `sys.exit(main())` would exit 1 and print the string
as an error, turning a success into a failure on the way past).

**The lesson, in one line.** Before trusting an exit code, make a command fail on purpose and
look at `$?` - and take it without a pipe, because `cmd | tail` reports *tail's* status and
will show you a 0 that was never the command's.

### 501 (was 89 - renumbered, see note) - the gate for the 2^31 GEMM defect asked CUDA whether Apple had memory, and skipped

**2026-09-23, Apple/Metal campaign.**
`tests/unit/kernels/test_a_gemm_beyond_two_billion_elements.py` exists for one defect: a GEMM
whose output holds more than 2^31 elements must address every element. It gates its own memory
need with

```python
def _cuda_free_bytes():
    cuda = ctypes.CDLL("libcudart.so")
```

Off CUDA that load raises, the helper returns 0, and the test skips with:

```
SKIPPED: needs 5.3 GB free on one card - C is 4.2 GB and A is 134 MB, plus headroom;
         0.0 GB free
```

**"0.0 GB free" reads as a busy card.** It actually means "this probe cannot see this
machine". A reader has no way to tell the difference, and the gate for a live defect reported
itself as merely deferred.

**The defect is present on this machine.** Bracketed before the gate was touched, everything
held constant but M, bf16, N=512, K=64:

| C elements | vs 2^31 | deviation vs the fp64 oracle |
|---|---|---|
| 2 048 000 000 | under | **0.002141** (the bf16 mantissa floor) |
| 2 201 600 000 | **over** | **1.0** |

**Made portable, then RED.** The probe now asks `DeviceAllocator.device_free_bytes`, which
answers on every backend the engine supports - the right authority for a question about the
engine's own device. The test then RUNS on Metal and fails as it should:

```
row 1048576 (past the int32 boundary at 1048576):
array([nan, nan, nan, ...]) vs array([10.215995, -6.7434797, -17.018623, ...])
```

Rows past `2**31 // N` come back NaN. The int64 promotion of the row and column offsets
(`matmul.py:230,257`) fixed this on CUDA in 2026-09-14; the same source is still wrong on the
Metal backend, and no one could have learned that from this file.

**Consequence beyond the test.** The census key
`addmm M_BUCKET=4194304 N=540 K=180` - C of 2 264 924 160 elements - is the single key of 3 106
that certification could not certify. Its deviation is 1.0 for this reason. It is also served
**unscreened** at runtime: `arguments total 12079985400 bytes, over the profile's screening
budget 1073741824`, so the consensus screen is skipped on budget grounds and nothing verifies
the configuration either.

**The lesson, in one line.** A gate that probes the HOST with a vendor library is a gate that
silently disappears on every other vendor - and it disappears with a message about memory,
which is the most believable excuse there is.


---

### 93 - a source-inspection gate that a COMMENT could satisfy, and then break

`tests/unit/prism/test_a_strategy_that_loads_its_own_weights_is_installed_first.py::test_install_happens_before_the_skip_returns`
asserted an ordering inside `RuntimeExecutor._ensure_weights_loaded` by searching its raw
source text:

```python
block = src[src.find("loads_own_weights"):]
i_install = block.find("install_fn(comp_name, executor)")
i_return = block.find("return")
assert i_install > -1 and i_return > i_install
```

**What it would do if the code were wrong**: on 2026-09-22 the code was made *more* correct -
the unconditional `return` became `if took_over: ... return`, so a whole component the
strategy manages but does not stream is loaded by the runtime instead of being skipped. The
cell went RED: `assert (913 > -1 and 504 > 913)`. Nothing about the executable ordering had
regressed. The explanatory comment added above the call contains the word *returns*, and
`find("return")` matched it 400 characters before the statement it was looking for.

The same weakness runs the other way and is the reason this is a register entry rather than a
fixed typo: a `return` written only in a comment would have SATISFIED the ordering just as
easily. The gate was reading prose and reporting it as structure. Its green never meant what
it was read to mean, in either direction.

**Repair.** The source is tokenised and its comments and docstrings removed before any
`find`, and the search string is the tokenised spelling. The invariant is unchanged - what
changed is that the instrument now looks at code. A second cell was added for the new
invariant (the skip is taken only when the strategy SAYS it took the component over), and a
third asserts it on the strategy's behaviour rather than on its source, because a behavioural
cell cannot be satisfied by any sentence at all.

**The lesson, in one line.** A gate that greps source text is measuring a document, not a
program: strip the prose before you assert on the structure, and prefer a cell that calls the
thing over one that reads about it.

---

## Numbering: a per-machine range, because sequential numbers collided twice in one day

Two entries written on this Mac (88, 89) collided with two written on the rack the same day,
which had to renumber them on merge. The register is append-only and both machines append; a
single sequence cannot survive that, and the collision is the SCHEME's defect rather than
either machine's.

**Ranges from 2026-09-23: the rack takes 1-499, this Mac takes 500-999.**

`88 -> 500` and `89 -> 501` above, with the old number kept in the heading so a citation made
before the move still resolves - `230a0f7a` cites 88 and `2cc31a30` cites 89, and both commits
are already pushed. Nothing else is renumbered: entries below 88 are the rack's and stay.

`115 -> 506` (2026-10-05, merge-queue-18): an entry written on this Mac inside the rack's range
(`a-queue-never-blocks-at-its-head`) met the rack's own 115 on merge; it moves into this Mac's
block with its old number kept in the heading.

---

### 94 - the register's own gate went blind the moment the numbering scheme changed

`tests/unit/docs/test_vacuous_gate_register_counts_itself.py` matched an entry heading with

```python
re.match(r"^### (\d+)(?:[-–](\d+))?\s+-", line)
```

: the em-dash required immediately after the number. When the rack and the Mac agreed on
per-machine allocation blocks (rack 1-499, Mac 500-999) after appending the same number twice in
one day, the Mac's renumbered entries arrived spelled

    ### 500 (was 88 - renumbered, see note) - `neurobrix`'s exit status could not express failure

with a parenthetical between the number and the dash, so the citation stays readable. **Those two
entries matched nothing.** They were invisible to both cells: the stated count said 93 while 95
entries were present, contiguity was computed over a list that silently excluded them, and the
gate was **GREEN**.

**What it would do if the register were wrong**: exactly what it did - nothing. A counter that
cannot see an entry is worse than no counter, because its green is read as a count. And this file
is the gate on the register that exists to catch precisely this.

The failure was not introduced by carelessness in the heading; it was introduced by a CONVENTION
CHANGE that the gate was never told about. A gate pinned to a spelling breaks silently the first
time the document's own convention moves, and the direction it breaks in is always green-when-
blind rather than red-when-blind.

**Repair, and it is three cells rather than a looser regex.** The pattern now admits a
parenthetical; the loosening immediately surfaced a second problem - an ADDENDUM heading
(`### 62 (addendum, 2026-09-16 evening) - …`) deliberately re-uses its entry's number and would
have been counted twice - so the counter reads the register's own word `addendum` and skips it,
while asserting that any OTHER repeat is an error. Contiguity is checked per BLOCK, because from
1 alone the Mac's 500 reads as a gap of 406. A third cell refuses any number outside every
declared block, which is the collision that created the scheme.

Seen RED on three injections: a number outside every block; a duplicate not marked an addendum;
an entry deleted from the Mac's block rather than struck in place. Green on restore.

**The lesson, in one line.** When a document's convention changes, the gate that reads it is part
of the change: a pattern that no longer matches does not fail, it stops counting.

---

### 95 - this rack's certified directory does not record whether it was screened

Raised by the Mac on 2026-09-22: on Apple, a shape whose arguments exceed a 1 GiB budget is
seated without the consensus screen and the entry says so -
`"provenance": "fastest among candidates nothing verified - NOT a validated setting"`. Measured
here before answering:

    total certified entries (nvidia): 12 871
    entries with screened == False:        0
    entries carrying the key at all:       0     <- every one is None

`src/neurobrix/triton/autotune_cache.py` writes `screened` ONLY when the key appears in the
`verified` or `unverified` map the screen builds. Not one CUDA entry carries either, so the
honest reading of this directory is **not** "every entry here was screened" - it is "the field
that would record the answer was never written".

**What it would do if the entries were unscreened**: report nothing, which is what it reports
now. Absent key = silence, read as assurance - the family this project already names as
*instrumentation that lies by construction*. The Mac's artefact is noisy about its own
provenance; ours is silent, and silence is the worse of the two.

**Not repaired here, deliberately.** Writing the field is a one-line change; making it TRUE for
12 871 existing entries is a re-certification, and choosing the screening rule is a separate
decision - a fixed byte budget is a rule about COST while the question is CORRECTNESS, so
scaling it only moves which shapes go unverified. The recommendation put to the Mac and owed to
the owner is a windowed screen: a bounded slice of the output against the fp64 oracle at fixed
cost, placed at the tile holding the largest linear index the shape reaches, which removes the
constant instead of giving it a better value and lands exactly on the 2^31 class that motivates
screening large shapes at all.

Detail and the exchange: `nbx/campaigns/2026_09_22_mochi_prism/screening/UNSCREENED.md`.

**Where the rule stops applying, on both machines.** The Mac's point, and it sharpens the
entry: the shapes that skip the screen are not a corner of the budget, they are where the
budget's rule ceases to apply at all. Their addmm key carries 4 646 662 144 bytes of arguments
against a 1 073 741 824-byte budget; the conv shape this rack swept on 2026-09-22 carries
4.6 GB. Neither is near the line. And large arguments are exactly where index arithmetic
crosses 2^31, so the shapes the screen declines to check are the shapes most likely to need it.

**The lesson, in one line.** "We screen our kernels" and "our artefact has no field saying
whether we screen" are the same sentence until someone greps for the field.

---

### 96 - "certified" asserts FASTEST, and a third of the directory cannot support it

A certified entry names one config and its proof carries `best_ms` and `second_ms`. The word
the directory uses for that config is *fastest*. Measured on 2026-09-23 across the whole nvidia
directory - 25 468 proofs, counting the 32 GB variants - the winner's margin over the runner-up:

    p5       0.03 %      p25   0.42 %      median  3.13 %      p75  7.54 %      p95  20.44 %

and the host's own run-to-run spread, measured on this rack through the engine's `do_bench`
(one matmul config, 1024^3 fp16, 25 timings): **0.40 % stdev, 1.05 % p5..p95**.

    proofs decided by a margin SMALLER than that spread:  8 443 of 25 468   (33.2 %)
    under 0.1 %:  3 499  (13.7 %)

**What this gate would do if the ranking were wrong**: nothing. There is no cell anywhere that
compares a proof's margin against the machine's resolution, so a config chosen by a coin flip
inside the noise is recorded, committed and served in exactly the same words as one that won by
20 %. The artefact's confidence is uniform and its evidence is not.

**What it does NOT mean.** Those entries are not incorrect: each carries its own `deviation`
against the fp64 oracle, inside `tolerance`. And little performance is at stake - two configs
within 1 % cost the same to run. What is unsupported is the claim, not the config.

**Why it still matters here, specifically.** This project already holds that *a kernel's
compiled arithmetic is part of the bytes*. If a re-certification seats a different config for a
third of the directory - and by construction it may, since the two are indistinguishable - then
the kernels change and byte-identical output across re-certifications is not guaranteed for
those shapes. The determinism this rack depends on rests on the directory not being re-swept,
rather than on the directory being reproducible. That is a load-bearing assumption nobody wrote
down.

**The repair is not a quieter host.** 13.7 % were decided under 0.1 %, which no host resolves.
It is in what the entry claims: below the machine's measured spread, the honest record is
"either config is certified, this one is PINNED for determinism and pinned arbitrarily" - and a
re-certification then knows to keep the pin instead of silently re-seating. The margin is
already recorded; only the claim needs to change.

**Host note, and it is a person's terminal, not a defect to fix.** `watch -n 0.5 nvidia-smi` has
run on `pts/0` for nine days, parented to an interactive shell - the owner's live view of the
rack. It has been beside every timing this rack has taken. It was NOT killed and must not be;
the counterfactual measurement is therefore unavailable, so the 1.05 % above is the spread under
current conditions and not an attribution to any one cause. A second poller WAS closed: a
2026-09-18 campaign's unbounded 30-second `nvidia-smi` loop, three days past its campaign's last
write.

**The lesson, in one line.** An artefact that records its evidence and then states a stronger
claim than the evidence carries is not lying about the number - it is lying about the word, and
the number sitting right beside it is what makes that findable.

---

### 97 - a `git checkout` restore is a no-op on an untracked file, and the injection harness assumed otherwise

Three deliberate injections were run against
`tests/unit/container_symbols/test_a_weight_dim_is_never_a_request_symbol.py` and its detector
`tools/weights_are_not_symbolic.py`, each followed by

```bash
git checkout tools/weights_are_not_symbolic.py 2>/dev/null
```

**The file was untracked.** `git checkout` had nothing to restore it from, failed silently into
`2>/dev/null`, and two of the three injected edits stayed in the tool. The suite was left RED
and - this is the part that matters - had the injections been made in the opposite order, or
had the last one happened to be harmless, the tool would have been committed **carrying an
injected defect, with a green suite over it**.

**What this would do if the code were wrong**: exactly what it did. The restore reports nothing,
`git status` shows `??` rather than `M`, and a `git diff` shows nothing either, because an
untracked file has no baseline to differ from. Every instrument that would normally reveal a
dirty tree is blind to a file git does not track.

The same family as the self-matching `pgrep` that killed this session's own shell: a command
that silently does nothing when its assumption about the world is wrong, inside a harness whose
whole purpose is to leave the world as it found it.

**Repair.** An injection harness copies the file to a scratch path FIRST and restores from that
copy, never from git - the copy exists whatever git knows about the file. Where a gate's
subject is new in the same change, that is always the case, and it is exactly when injection
proofs are being run.

**The lesson, in one line.** A restore that cannot fail is not a restore: back up what you are
about to break, from somewhere that does not depend on the thing being tracked.

---

### 98 - a gate pinned to one container went stale when that container was rebuilt, and its red meant nothing

`test_a_derived_relation_break_is_reported_not_swallowed.py` pinned `mochi-1-preview`, whose VAE
broke `height` and `width` on `v*2` - the measurement that motivated splitting adjudicated from
unadjudicated frozen dims in the first place. On **2026-09-22 at 17:44** that container was
rebuilt and the spatial breaks went away. Good news, and it left the cell asserting something
no longer true of the cache.

It was RED from 17:44 until 2026-09-23, through several full suite runs, and nothing acted on
it - because a red whose cause is "the world moved" reads exactly like a red whose cause is "the
code broke", and the cheapest response to either is to look away.

**This is the register's usual concern inverted.** A vacuous gate passes when it should fail; this
one failed for a reason that had nothing to do with what it guards. Both end the same way: the
signal is discarded. A gate that cries wolf is disabled, and a gate that is disabled is a gate
that was not there when it mattered.

**What made it fragile**: the subject was ONE container, and a container is DATA that another
workstream rebuilds without knowing which cells depend on it. The defect class is alive - 9 of
59 containers still report a derived spatial break (Flex.1-alpha `v//4`, Open-Sora-v2 `v+2`,
four PixArt `v//8`, SANA-Video `v-1`, Sana-1600M `v*2`) - so nothing about the gate's purpose
had expired. Only its example had.

**Repair.** The subject is DISCOVERED: the fixture walks the cache for a container that
currently reports a derived break, and skips loudly if none does, which would itself be news
worth having. The relation check became arithmetic - `v*2` must give twice the build-time value,
whatever the container - instead of one model's remembered literals 28 and 44. The historical
mochi measurement is kept as prose, where a number that can go stale belongs.

**The lesson, in one line.** A gate whose subject is data is hostage to whoever next regenerates
that data: assert the CLASS and discover the example, or your gate has an expiry date nobody
wrote down.

### 502 - a verification on a warm replay cache measures the cache, not the directory

**2026-09-23, Apple/Metal campaign.** Verification judges "zero miss" by counting
`no certified setting` lines in each model's run. A key that is NOT certified but IS in
`~/.neurobrix/replay_cache/autotune_configs_<arch>.json` is served from there, silently, and
the run prints no such line. The count is then a property of the cache.

**Measured.** After an earlier standalone run of the same cell:

```
runtime-swept configs cached:                          42
cached configs NOT in the certified directory:          9
```

Kokoro-82M reported **8 autotune misses** when run with a cold cache and **0** an hour later,
with nothing certified in between. Nine of the ten cells then read "0 misses" and the whole
`--triton` arm looked clean. It was not: the arm had inherited a cache warmed by my own
earlier probing.

**Why it is not merely a stale-cache nuisance.** The replay cache is working as designed - the
engine's own message says a runtime sweep "is kept in `~/.neurobrix/replay_cache`, never in
the engine's directory". The cache is the correct place for an unverified setting. The defect
is that the INSTRUMENT counting misses cannot distinguish "served from the certified
directory" from "served from a runtime sweep", and those are the two things verification
exists to tell apart.

**The rack hit the same shape on CUDA the same night**, from the other side: their
`test_a_conv_input_beyond_two_billion_elements` passed in 3.96 s warm and took 1 266 s cold,
because warm there was no sweep at all - a seated config replayed. Warm caches make a gate
fast and make it measure something else.

**Fixed** by clearing `autotune_configs_*.json` before the arms run
(`campagnes/2026_09_22_apple/scripts/verify_all.sh`), with the warm cache preserved beside the
logs as evidence. The exclusions file is deliberately NOT cleared: it records configs proven
to diverge, and deleting it would discard knowledge that protects correctness.

**The lesson, in one line.** Before believing a "zero miss", ask what the run would have done
had the cache been empty - and if you cannot answer, empty it.


### 503 - 88 % of the Apple directory's speed rankings are inside this chip's own noise

**2026-09-23.** Prompted by the rack's register 96, which measured the same thing on CUDA and
found 33.2 %. Every proof records `best_ms` AND `second_ms`, so this is measurable rather than
arguable. Measured over all **4 061** Apple proofs, comparing each winner's margin over the
runner-up against this chip's p95 spread FOR THAT DURATION BAND
(`apple_m4_pro.yml`, `autotune.loss_tolerance.bands`):

```
margin of winner over runner-up:  p5 0.12%   p25 0.76%   median 5.18%   p95 48.43%

decided by a margin SMALLER than the chip's spread:  3 578 of 4 061   (88.1 %)
under 0.1 %:                                            166           ( 4.1 %)

by band:  p95 51.08% ->  1685/1798  (93.7 %)     [< 1 ms]
          p95  7.91% ->   535/ 607  (88.1 %)     [1-2 ms]
          p95  5.08% ->   473/ 550  (86.0 %)     [2-5 ms]
          p95 14.77% ->   885/1106  (80.0 %)     [> 5 ms]
```

**88.1 % here against the rack's 33.2 %.** They predicted Apple would be worse under a
unified-memory allocator with OS-managed clocks, and it is, by a factor of nearly three. Even
in this chip's quietest band - 2-5 ms, the one this campaign's own doctrine says is the only
place a timing verdict means anything - 86 % of rankings are inside the noise.

**What this does NOT say.** It is not a correctness claim. Every entry's `deviation` against
the fp64 oracle is inside tolerance; that part of "certified" is measured and holds. Two
configs within the noise also cost the same to run, so nothing is slower than it should be.

**What it does say.** The unsupported word is *fastest*. And it bites for a reason specific to
this project: a kernel's compiled arithmetic is part of the bytes, so if a re-certification
seats a different config - and for 88 % of entries it may, by construction - byte-identical
output across re-certifications is not guaranteed. **The determinism this project relies on
rests on the directory not being re-swept, and nobody had written that down.**

The rack's recommendation, which I adopt: the fix is not a quieter host (4.1 % were decided
under 0.1 %, which no host resolves) but a change to the CLAIM - below the machine's measured
spread, record "either config is certified; this one is PINNED for determinism, and pinned
arbitrarily", so a re-certification keeps the pin instead of silently re-seating. The margin
is already in every proof; only the word changes.

**Owner's call**, on both machines, since it restates what "certified" asserts for 3 578
existing Apple proofs and 8 443 CUDA ones. Not implemented here.

**The lesson, in one line.** A verdict of "fastest" needs the margin AND the host's spread;
recording only the winner makes an unfalsifiable claim out of a measurement already in hand.


### 504 - the certifier cannot validate a launch the wrapper split, and reports it as divergence

**2026-09-23.** `mm`/`addmm` now band their launch above 2^31 output elements (`104050a8`),
because the Metal lowering writes nothing past row `2**31 // N` in a single launch. The engine
is correct after that change - measured 5.39e-07 against the fp64 oracle where it was 1.0.

**The certifier still refuses the key, and its reason is now wrong.** `certifying_run`
intercepts the wrapper's kernel launch and the config sweep re-runs `tuner.fn.run` on the
args it captured. With banding those args are the FIRST BAND's - `M = 3 974 879`, `c` a view
of rows 0..3 974 879 - while `oracle_fn()` is a closure over the SYNTHESIZED full arrays and
`RowWindowedOracle` places its third window at rows 4 187 446-4 194 304. That window is
outside the band. Comparing a band against a whole-output oracle yields deviation exactly
1.0, and the certifier reports "every config diverges from the fp64 oracle", which is a true
sentence about a comparison that should never have been made.

**So the failure changed meaning without changing its message.** An hour earlier the same line
meant "the kernel writes zeros past 2^31". It now means "the oracle and the launch cover
different rows". Same text, same exit path, different defect - and nothing in the message
distinguishes them. That is what puts this in this register: the instrument reports a
divergence it is not entitled to measure.

**Not fixed, and deliberately.** The fix is to build the oracle from the intercepted args
rather than from the synthesized arrays, or to have a windowed oracle refuse a window that
falls outside the tensor it is handed. Either changes oracle semantics for all 3 178 certified
Apple proofs and 12 871 CUDA ones, and neither can be re-verified in the hours left. One key
is not worth that trade taken blind.

**What it costs today:** exactly one census key of 3 179 - `addmm M_BUCKET=4194304 N=540 K=180`,
the only key in the census whose output exceeds the threshold, measured rather than assumed.
No model output is affected: `swinir-classical-x2`, the only model whose census demands that
shape, does not form it on its real path and verifies clean with 0 misses.

**The lesson, in one line.** When a wrapper may split a launch, an oracle built for the whole
operation is not the oracle for what actually ran - and a comparison across that mismatch
fails loudly in the vocabulary of a numerical defect.

### 505 - the reshape report sat in the compiled op set, and the census that ran it measured mode 2

**2026-09-24.** The first step of the owner's two-step decision on `_reshape` is a report-only
pass over the 59 containers: which ones would a refusing reshape reject? `c59c81ad` put the
instrument in `kernels/metadata_ops._reshape` and pinned it with
`test_the_reshape_report_counts_inventions_not_inferences.py`: it fires on an invention, and it
stays silent on an inference, on an exact match, and when unset. The test was green.

**The pass could not reach it.** `reshape_report.sh` runs the census with
`--modes triton,triton-sequential`. Mode 2 dispatches `aten::view`, `aten::reshape` and
`aten::_unsafe_view` through `kernels/dispatch._resolve_view_shape`. `metadata_ops` is the
compiled op set, which nothing under `triton/` imports. Mode 1 under a census shadow is a door
that refuses (`c59c81ad` itself). So every container would have reported 0 sites, whatever
its graph. Three did (Allegro-TI2V, Allegro, CogVideoX-2b: 18 shadow runs, 0 sites) before the
pass was stopped. A Kokoro-82M census with the variable set never created the report file,
and the file is opened in append mode, so its absence means the function was never entered.

**What would the test have done if the pass were wrong?** Pass. It called `_reshape`
directly, so it proved the predicate and said nothing about reach. The pass was the other half
of the proof, and nobody had seen it record anything.

**Repaired at the site mode 2 reaches.** `dispatch._report_invented_shape`, called from
`_resolve_view_shape`, uses the same predicate and the same record (plus `site`), and has no
1-D exemption, because `NBXTensor.view` does not validate numel. Seen three ways:
* the twin test `test_the_mode2_reshape_report_counts_inventions_not_inferences.py` was red
  before the instrument (2 failed: the two invention cases) and green after (6 passed);
* reach, from an entry counter loaded via `sitecustomize` (no engine change): a
  PixArt-XL-1024 shadow at 1024x2048 enters the resolver **2 932** times (1 107 with a -1,
  **0** mismatches without one), and Kokoro-82M enters it 427 times at both a 3-character
  and a 110-character prompt, with 0 mismatches;
* fired on a deliberate injection in a live Kokoro shadow (one target's first dim doubled):
  exactly one record, `[1, 7, 128]` -> `[14, 128]`, ratio 0.5.

**The report's scope, written before its count is read.** A census runs each container at its
own default request, so the pass answers "which containers invent a shape at their default
input". It does not answer "at any input". A near-zero count is then a finding about the
default inputs, not a broken instrument. That distinction is why the reach and injection
proofs above come first.

**The lesson, in one line.** An instrument's unit test proves its predicate. Only seeing the
pass record something proves its reach, and a mode-scoped module is exactly where the two come
apart.

---

### 99 - a Prism plan depends on live host memory, so any two arms taken at different times are confounded

Chasing a gate hole, I ran two solver states over 177 plans each and found five that differed -
`GLM-4.1V-9B-Thinking` moving to `single_gpu`, four PixArt containers moving from
`single_gpu_lifecycle` to `component_placement_lazy`. It read as the discriminating case the
gate needed.

**It was not.** The same call that recorded `single_gpu_lifecycle` returns `single_gpu` now,
with `solver.py` byte-identical to the file that produced the first reading, four consecutive
runs all agreeing. Nothing in the code changed. What changed is the RACK:

* the correct arm ran DURING a 19-hour mochi render holding ~19 GB of pinned host memory for
  its zero3 partition, plus that render's page cache;
* the injection arm ran partly after it finished, with 243 GB of 251 free.

`_device_reading` bounds a unified reading by `profile.cpu.ram_mb` **and** by what the host
actually has. So the plan is a function of the machine's momentary state, and two arms taken at
different times measure that state as much as the change under test.

**What this gate would do if the code were wrong**: report five differences with complete
confidence, which is exactly what it did. The arms were internally reproducible - four identical
plans in a row - so nothing looked unstable. Reproducibility WITHIN a condition says nothing
about comparability ACROSS conditions, and that is the trap.

**Why it is worse than an ordinary confound.** This project already holds that nothing runs
beside a gate, and I applied that to timing measurements while treating a PLANNER as pure. A
plan looks like arithmetic over a manifest; it is arithmetic over a manifest and a reading of
the host. Every Prism comparison this session took while something else ran carries the same
question - including the 177-plan refusal census, which ran while the render did.

**Repair.** Arms alternate INSIDE one process, with two reps each, and a difference counts only
when both reps of both arms agree. A plan census is a measurement with conditions, and its
conditions get stated like any other.

**The lesson, in one line.** Reproducible is not comparable: a measurement that repeats
perfectly under one set of conditions tells you nothing about a measurement taken under another.

---

### 100 - a ladder gate read the ladder's configuration, while the engine's consumer rebuilt it into something else

`tests/unit/prism/test_the_ladder_is_spaced_at_the_measured_noise.py` at `51e24662`, three
cells - lines 49, 105 and 115 - read `PRISM_DEFAULTS["memory_ladder_gb"]`: the ladder as
DECLARED. The engine never plans from that list. It plans from `memory_budget.memory_ladder_mb()`,
which converted each rung with `int(g) * 1024`, TRUNCATING every derived rung to a whole GB.
Rungs 4.0, 4.102, 4.207, 4.314 … all became 4, and the geometric ladder the change existed to
introduce collapsed back to the integers 4, 5, 6, 7 - a first step of 25 %, ten times the noise
the ladder was derived from, in exactly the low range the work was about.

**What the gate did while the code was wrong**: 10 of 11 green. The three cells computed their
spacing, their recovery and their granite-speech rung from a list the engine discards, so they
measured a ladder that does not exist at runtime and certified it. The eleventh cell went
through `memory_ladder_mb()` and was the only one that could see the collapse.

**Why it is this register's class.** Configuration is the RECIPE; what the consumer builds from
it is the DISH. A gate that tastes the recipe cannot tell whether the kitchen followed it, and
the one step between them - a conversion, a rounding, a set - is precisely where a defect
lives when the configuration itself is right. Both halves were individually correct-looking:
the list was right, the conversion was a one-liner nobody reread.

**Repair.** Every cell that asserts a property of the ladder reads it through the function the
engine calls (`memory_ladder_mb`, `rung_down_mb`), never through `PRISM_DEFAULTS`. The truncation
itself is fixed (`int(round(float(g) * 1024))`) on the same branch.

**The lesson, in one line.** Test the value the engine consumes, not the value it was given: the
conversion between the two is code, and code is where the defect is.

---

### 101 - a streaming gate asserted the strategy's NAME, and was green on a plan whose segments were cut against the wrong figure

`tests/unit/prism/test_a_component_over_the_rung_is_streamed_on_the_card.py` at `51e24662`
asserted `strategy == "layer_streaming"` for a component over the rung. The hunk it gated made
`_try_layer_streaming` CLASSIFY a component as streamed against the rung, but still CUT its
segments against the raw capacity (and fell back to the capacity with `or budget_bytes` when the
rung read 0). Under the Mac's own reading - PixArt, `text_encoder` 9 630 MB, rung 8 192,
capacity 10 638 - that plan names the right strategy, cuts 4 segments sized for 10 638, and
announces a peak above the rung it is budgeted at: a plan that is again a function of the live
reading, which is the one thing rounding the reading down exists to prevent.

**What the gate did while the code was wrong**: green. A strategy name cannot say where the
segments were cut. The same file also FOUND its scenario on the live machine instead of
constructing it, so when the ladder was re-spaced its three cells went red for a reason that had
nothing to do with streaming - red and green both meaningless, from one design.

**Repair.** The gate now pins the machine (injected host reading, rung imposed through the
`NBX_PRISM_BUDGET_MB` door), proves its scenario in a precondition cell from the solver's own
component estimate, and asserts the INVARIANT - streamed peak plus what stays resident beside it
≤ the rung. Seen failing: 6 red on main's solver, 3 red (the invariant cell alone) on the
`51e24662` hunk, 11 green on the fix, where PixArt cuts 7 segments peaking at 8 105.6 MB.

**The lesson, in one line.** Assert the property the strategy promises, not the label it wears.

---

### 102 - a gate built to prove the Mac's fix skipped every cell on the Mac, because it found its machine instead of carrying it

`tests/unit/prism/test_a_component_over_the_rung_is_streamed_on_the_card.py` at `49198d33` - the
gate landed to prove the Mac's PixArt refusal was fixed - read three things off the rack:

* the CACHE as a literal, `os.path.expanduser("~/.neurobrix/ca" + "che")`, the word split so a
  text search would not find it. Hiding a hardcode from the search that exists to find it is
  worse than writing it plainly. The engine resolves its cache through one door,
  `neurobrix.core.paths.cache_dir()` (`NEUROBRIX_CACHE`, then `~/.neurobrix/paths.json`, then the
  default), and on the Mac the models live on the mount that door names;
* a MISSING model answered with `pytest.skip`;
* two HARDWARE PROFILES by machine-local id - `default-9f169c79` and `default-ff6008b7`, both
  generated per machine and gitignored. The rack's V100 profile does not exist on the Mac, and
  neither exists on a third machine.

**What the gate did where it mattered**: on the Mac, **18 of 18 cells skipped**, in silence. The
gate that proves the Mac's fix proved nothing on the Mac. Pointed at the canonical mount, 16
passed; the other 2 needed the rack's profile. Found by the Mac, verified by the supervisor
2026-09-24 15:12 CEST. Reproduced here under the Mac's conditions (a HOME without the literal
path, the models reachable only through `NEUROBRIX_CACHE`, a tree without the gitignored
profiles): main's gate **18 skipped**.

**Why it is this register's class, and why entries 100 and 101 did not prevent it.** 100 said
test the value the engine consumes; 101 said construct the scenario instead of finding it. This
gate constructed the host reading and the rung - and found everything else: where the models
are, which machine the profile describes. A scenario is only constructed if ALL of its inputs
are, and a skip turns every input the gate forgot to construct into a silent pass.

**Repair.** `tests/unit/prism/_pinned_machine.py`, one brick for every prism gate that plans a
real container: the cache through `core.paths.cache_dir()`; a missing container FAILS, naming the
path and who configured it; each profile written from the values it had when the scenario was
measured and loaded through the engine's own loader; the host reading, both readings of a
discrete card (sharing facts AND the driver's free figure) and the rung pinned. Under the Mac's
conditions the rebuilt gate is **18 passed** (19 with the Mac's own container added); with a cache
that lacks the models it is **18 failed**, never skipped.

**Same pattern elsewhere, named** (cache literal and/or skip and/or a machine-local profile id):
gates touched this session - `test_no_component_falls_between_placing_whole_and_streaming.py`,
`test_the_encoder_tiling_path_is_reachable.py`, `test_a_one_at_a_time_rung_is_budgeted_one_at_a_time.py`
(rebuilt on the brick on their branches); gates on main from earlier sessions, not yet rebuilt -
`test_a_dtype_name_it_does_not_know_is_refused_not_halved.py`,
`test_a_plan_under_a_profile_assumes_no_more_host_than_it_declares.py`,
`test_a_segment_boundary_names_an_op_the_executor_still_has.py`,
`test_a_segment_budget_reserves_the_constants_it_runs_beside.py`,
`test_a_strategy_that_loads_its_own_weights_is_installed_first.py`,
`test_only_a_whole_view_describes_the_machine.py`.

**The lesson, in one line.** A gate that skips when its machine is missing has not been run; it
must carry its machine, or fail.

---

### 103 - a plan census compared 177 identical errors and reported "0 differ"; a gate cell ran where the two figures it judged were equal

Two instruments of the same afternoon, each seen empty before it was used, and one class: **the
scenario could not produce the difference the instrument exists to detect.**

**The census.** To measure which plans a Prism change moved, two solver trees ran the whole cache
under a pinned machine, from frozen git worktrees. Result: 177 plans, **0 differ**. Every one of the
177 rows in BOTH arms was `RAISED FileNotFoundError: Hardware profile 'default-…' not found` - the
machine profiles are generated per machine and gitignored, so a worktree holds none (register 102's
class, in my own instrument, an hour after writing 102). Two identical failures compare equal. Read
before it was reported. Repair: the profiles are read from the live tree, and the census now REFUSES
to finish when any plan could not be made for a reason outside the solver's own decision.

**The cell.** `test_cpu_streaming_sizes_its_cache_against_the_host_it_runs_on` asserted that a host
strategy's KV cache fits the HOST budget. It ran on the Mac's profile, where the host rung and the
GPU rung are both 16 384 MB. With the defect injected (the cache judged against the GPUs), it
**passed** - 22 of 22 green. Rebuilt on a dedicated V100-16GB (rung 15 564.8) beside a host with
22 000 MB free (rung 20 480), serve mode, with a precondition that the two figures differ: the
injection now fails it ("1 545.3 MB beside a 14 019.4 MB peak fits the GPU rung - sized against the
GPU, not the 20 480 MB host").

**The lesson, in one line.** A comparison is only as wide as the difference its scenario can
produce: two arms that fail alike, or two figures that happen to be equal, agree for no reason.

---

### 104 - a gate pinned what a strategy's DOCSTRING says it holds, and the flow holds more

The one-at-a-time gate (WIP branch, febc4842; ported into the Prism landing the same afternoon)
asserted that `lazy_sequential`'s KV check combines component costs by MAX - "drops the requirement
from sum(components) to max(component)", its own docstring - and pinned "MiniCPM-o-4_5 on the Mac
plans lazy_sequential" as the fix it proved. Three injections turned it red; it looked earned.

**What it did while the premise was wrong**: green. The strategy LOADS one component at a time; the
FLOW decides what stays. The VLM flow unloads an encoder after its single use but runs the decode
loop with the LM and its head resident together (`triton/flow/vlm.py`: vision unloaded at 298, the
LM only after the loop at 635), and in serve mode (`persistent_mode`) it unloads nothing. MiniCPM's
`llm.model` + `llm.lm_head` = **16 516.2 MB, over the Mac's 16 384 MB rung before any cache**. The
plan the gate celebrated would hold that pair plus the cache on a budget it exceeds. The census had
already recorded it as a success ("MiniCPM on the Mac: refused -> lazy_sequential"). The refusal on
main was honest arithmetic, and the gate had pinned an over-acceptance as the fix.

Every injection the gate went red on tested the ARITHMETIC of MAX (order independence, the zero3
cost, the subtraction). None could test the PREMISE, because the premise came from the same
docstring the cells were written from. Found by following a reviewer's unproven remark ("nothing
proves the KV cache and co-used components are not resident together") into the flow code.

**Repair.** The gate no longer pins a MAX; it pins main's own SUM - the bound that holds for every
flow - and the measurement that shows why (the persistent pair over the rung). A first repair modelled the lifecycle (persistent together + the largest
transient, the sum when served) and a review showed it was still incomplete in the out-of-memory
direction: the speech legs load their talker groups beside the LM, the triton dual_ar flow loads its
quantizer with the model resident (the compiled one unloads first - an R30 asymmetry), and served
lazy plans are NOT persistent (`serving/engine.py` sets `persistent_mode` only for eager
strategies), so "served = sum" was my premise, not the code's. A one-at-a-time combination waits
on a lifecycle model that reads what each flow keeps. Two cells pin the measurement (MiniCPM's
persistent pair exceeds the rung) and the consequence (the specific "No strategy can fit model +
KV cache" refusal). The capability this exposes is named, not hidden: no rung streams a component
that fits alone but not beside its co-resident partner.

**The same premise, still live elsewhere (pre-existing, main-identical, named):** the
`single_gpu_lifecycle` gate and its KV branch budget `persistent + max(transient)`; the `single_gpu`
cold KV branch uses `max(total)` while its own gate uses `sum(weights) + max(activations)` (the
strategy is eager) and a comment says the two "must match"; the `cpu_streaming` gate accepts on
`max(component)`, so for a KV family whose SUM exceeds the host budget the "always runs, slowly"
last rung is unreachable. Each is a docstring's claim about residency that no flow was read for.

**The lesson, in one line.** A strategy's docstring says what it loads; the flow says what stays -
test the second.

---

### 105 - every streaming gate judged the plan or the binding; the pieces computed something else, and only running them whole-against-pieces could say so

Four gates stood over `layer_streaming` by 2026-09-24: the plan's strategy (101), its peak under the
rung, the binding of every symbol in every piece at three sizes, and the plan census. All green on
PixArt's T5. The Mac rendered the plan and it died on an unbound symbol (23375102) - the binding gate
then caught that, red on main. But with the binding fixed, the pieces RAN and computed a different
answer: rel L2 0.46 % from the same component run whole, while the whole component run twice was
bit-identical. Each piece fed the whole run's own seam values diverged 0.15-0.25 % by itself: the
executor cast every SEAM input to the compute dtype, as if it were a model input, narrowing an fp32
island to bf16 at every piece's entry. The same rule was written three times (triton, torch
sequential, compiled), so the fix was three sites.

**What every earlier gate did while the pieces were wrong**: green. A plan cell cannot see
arithmetic; a binding cell sees shapes; neither executes a kernel. A render could have "passed" on
a picture that looked right.

**Repair.** `tests/regression/test_a_streamed_component_computes_what_it_computes_whole.py` with
`tools/streamed_component_vs_whole.py`: the component run WHOLE (twice, so a difference can be
attributed) and through the real `LayerStreamingStrategy`, same inputs, BIT-identity required, at
batch 1 / 2 / 8 in every engine where the whole component runs. Seen failing on main: the Mac's
UnboundSymbolError on PixArt-XL-1024, rel L2 0.42 % on PixArt-XL-2-1024-MS. 18/18 bit-identical after.

**The lesson, in one line.** A decomposition is proven by recomposing it: run the parts and the
whole on the same input, and require the same bytes.

---

### 106 - the boundary gate compared the plan's graph with itself; the strategy cut another one

`test_a_segment_boundary_names_an_op_the_executor_still_has.py` landed (2026-09-22) the invariant
"every boundary the partition produced is present in the graph that will run", and asserted it as
`boundaries_present(normalize_for_branch(raw), bounds)` - the boundaries cut on the normalised
graph, looked up in the SAME normalised graph. True by construction. The graph that runs was
assumed to be the normalised one because a sequence rewrites its graph in place; but a streamed
component's base executor holds no weights and never compiles, so the graph `layer_streaming`
checks is the one LOADED. The Mac then counted 26 refusals, six models, both triton engines
(9337ccf6): `the plan's segment boundaries are not in 'language_model's graph (1 of 14 op ids
absent, e.g. 'custom.swiglu_fused::18')` - every absent id a fused op, every other boundary
present. Two more holes behind the same assumption: `triton_sequential` never fuses, so its plans
were cut on a graph it does not run; and a MoE LM packaged under `multimodal` is fused by the
runtime once its flow declares it, which the plan did not do - Qwen3-Omni's thinker, 12 132 ops
-> 4 300 (Qwen3-VL's stacked experts are not touched by that pass; its 48 absent of 192 were the
swiglu cause).

**What the gate did while the strategy refused**: green, 10 cells, at four rungs.

**And the first repair's own gate was empty for one half.** With the MoE declaration injected OFF,
the Qwen3-Omni cell stayed green: its 2-piece plan put its four boundary ids on ops the fusion does
not touch. A presence check fails only by the luck of where the cut falls.

**And the repair's first cell rebuilt the runtime in another order.** It declared the MoE on the
base executor before cutting; the vlm flows load the LM - which builds its pieces - and declare
only AFTER. Green on an order production never runs (the guardian, 2026-09-25); in production
order the door refused Omni (planned 4 300 ops, cut 12 132).

**Repair.** The strategy cuts `normalize_for_branch(base graph)` - one function, both sides; only
mode `triton` gets the branch rewrites; Prism decides the MoE declaration by the one rule its
weight sizing already used (`_moe_declaration`) and the decision TRAVELS ON THE PLAN to the
strategy, so the pieces are cut fused whatever order the flow declares in; and a DOOR: the plan
carries the fingerprint of the graph it cut (op count + sha256 of the execution order) and
`layer_streaming` refuses any other - when it builds the pieces, and again before the first run,
once the flow has declared what it declares. `tests/regression/test_a_streamed_lm_cuts_the_graph_prism_cut.py` builds the base
executor the way the runtime builds it and the pieces through the real strategy, for the Mac's six
models at the Mac's rungs, and runs granite-speech's LM whole against its pieces - red on the
engine before the repair with the Mac's exact refusal (`2 of 16 op ids absent, e.g.
'custom.swiglu_fused::15'`, triton and triton-sequential; 8 cells red), bit-identical after. Each
part SEEN failing by injection: triton-sequential fusing again turns the executed cells red (pieces
not bit-identical); Prism not declaring the MoE turns the Omni cell red at the first-run check (the
flow fused what the plan cut unfused); the strategy ignoring the plan's declaration turns it red
when the pieces are built.

**The lesson, in one line.** An invariant between two graphs must name both graphs, and one of them
must be the graph the other side actually holds.

---

### 107 - every streaming gate ran the component; the flow reads its executor by name, and no gate ran a flow

By 2026-09-25 four gates stood over `layer_streaming` and executed real pieces: the binding of every
symbol (A), whole-against-pieces bit identity (105), the cut on the graph Prism cut (106) and the
plan's reserves. All green. The Mac then counted 30 streamed VLM and audio-LLM runs refused before
their first piece (9337ccf6): `Audio-LLM stage 'language_model' requires embed_tokens weight.` A
flow reads the token embedding BY NAME from its LM's executor, outside the graph; a whole
executor holds it because the loader keeps every non-block key for that reader; a streamed base
held nothing. Behind it, a second defect no gate could see either: every PIECE loaded every
non-block key with every run - the embedding into pieces that never read it - and the plan
reserved none of it (0 MB beside the pieces against 384-1 600 MB held on the four models measured).

**What the gates did while the flow could not start**: green. Each drove the component through
`streamed_component_vs_whole.py`, which feeds it its inputs directly; the flow's by-name read never
happened in any of them.

**And behind it, a third a token gate alone would have passed:** GLM-4.1V streamed decoded the
same tokens as whole with logits off (30.3190 vs 30.3169 at step 0) while whole run twice was
identical - every piece had its calibration record REFUSED ("measured on another graph": the
record is keyed to the whole graph's signature) and ran the conservative precision contract.

**Repair.** For a component whose flow reads it by name (its graph takes `inputs_embeds`), the base
holds every non-block weight resident (`load_flow_read_weights`) and Prism reserves them beside the
pieces; a piece loads only what its ops consume (`_flow_reads_weights = False`) and borrows a
non-block weight it consumes from the base - one copy; every piece runs under its COMPONENT's
precision contract, resolved once on the whole graph and lent (`_contract_from`). `tests/regression/test_a_streamed_stage_serves_the_flow.py` runs the real flow through
the CLI, whole and streamed, and requires the decoded token ids - or the top-4 ids AND logit values -
identical: red on main with the Mac's exact refusal; with the contract lent, the logits too. The
plan's reserve: `tests/unit/prism/test_a_streamed_stage_reserves_what_its_flow_reads.py`, red on
main (0 MB reserved), its oracle read from the index.

**The lesson, in one line.** A component is judged inside the thing that uses it: its caller's
reads are part of its contract, and a gate that feeds it by hand cannot see them.

---

### 108 - the binding gate checked the symbols a piece binds, not the tensors its ops name

`test_every_streamed_piece_binds_every_symbol_it_uses.py` (A) walked every symbol reference of
every piece and required it bound, at three sizes, for twelve streamed containers - green,
Flex.1-alpha among them. The Mac's two Flex rows then failed in the pieces, triton-sequential
(9337ccf6): `Cannot broadcast (1, 24, 512, 128) and (1, 1, 4608, 128)`. Flex's joint attention
concatenates its text and image queries through a `tensor_tuple` argument (`aten.cat::19`); the
image half was a seam, held by the piece as `input::aten.mul::97::out_0`, while the list still
named `aten.mul::97::out_0` - the seam builder aliased a single `tensor_id` and nothing inside a
list. Triton-sequential resolved the raw id to None and handed the kernel a shorter list; the
compiled triton engine met a string (`'str' object has no attribute 'ndim'`).

**What the gate did while the pieces named tensors they did not hold**: green. It asked whether a
symbol was bound; no cell asked whether a tensor an op names exists in the piece.

**Repair.** One argument walk (`layer_partition.rewire_arg`: `tensor_id` of any type,
`tensor_tuple`, nested `list`) shared by the seam builder, the triton sequence and the compiled
sequence's two rewrites (which had private copies without `tensor_ref` or an untyped id); a list
argument naming a tensor nobody holds refused in every engine - triton-sequential met None,
both compiled sequences passed the NAME as a tensor ("unknown tensor - shouldn't happen"), the
torch resolver already refused. The binding gate now also requires every
tensor an op of a piece names - inputs, argument lists, kwargs - to be produced in the piece,
received, or held as a weight or constant, with its own walk: red on main for Flex.1-alpha at all
three sizes and for Open-Sora-v2's transformer at 8 192 MB (a second model the rows had not
named). `tests/regression/test_a_streamed_piece_receives_every_list_member.py`: Flex's transformer
whole vs its pieces, bit-identical, triton and triton-sequential, both of the Mac's rungs - red on
main in both engines.

**The lesson, in one line.** A piece is a graph: check it the way the engine will read it -
every id every op names, in every form an argument takes.

### 109 - the rebuild gate's arms ran on the live tree under a frozen worktree's name

The rebuild gate's `--src <worktree>` put the worktree ROOT on `PYTHONPATH`; the package lives
under `<worktree>/src`, so the import fell through to the editable install - the live tree - and
every "old" and "new" arm of 2026-09-25 (PixArt-XL-2-1024-MS twice, Flex.1-alpha) ran on whatever
the live tree held at that minute, while the operator believed the arm frozen. The same path made
the frozen autotune state read `0 certified entries` (it looked for `<root>/neurobrix/config/autotune`),
so both arms swept every key and the old arms took thirty minutes instead of one. The first sign
was a kernel edit made in the live tree at 18:44 (the concat/stack int64 selection) appearing in
Flex's new arm at 18:46 - a change that could not have reached a frozen tree.

**What the gate did while it ran on the wrong tree**: PASS with bytes identical on both arms -
true, and proven on the same tree for both arms, so the PixArt verdicts stand; but a gate whose
arms follow the live tree measures the operator's last edit, not the commit it names.

**Repair.** `--src` refuses a directory without `neurobrix/__init__.py` (ZERO FALLBACK, names the
`<checkout>/src` form); the campaign scripts name `<worktree>/src`. Flex's new arm and gate re-run
on the frozen tree.

**The lesson, in one line.** A frozen tree is only frozen if the import resolves inside it - put the
package on the path and refuse a path that holds none.

### 110 - the certifier compared a band of the output against an oracle of the whole

`neurobrix autotune certify` synthesizes a key's inputs, calls the wrapper, and certifies at the
autotuner's seam - one oracle per key, computed over the whole synthesized product, its
comparison windows cut on the output tensor the LAUNCH carries. The `mm` wrapper band-streams a
product above `NBX_MM_MAX_OUTPUT_ELEMS` output elements (Metal's boundary, applied on every
backend) and keys every band on the whole shape's bucket, so mochi-1-preview's key
`matmul_kernel (4194304, 512, 256, IEEE, PROMOTE_B, fp32, fp16, fp32)` - an output of exactly
2^31 elements - reached the seam as two launches of 4 192 256 and 2 048 rows. The windows (rows
0-5086, the middle, 4 189 218-4 194 304) lay past the band tensor; the certifier read memory the
kernel never wrote (zeros, not the poison's NaN, which covered the band only) and refused the
key: "every config diverges from the fp64 oracle, best 1.0" (2026-09-25 22:47 UTC, card 3). The
same wrapper on the production path was correct at every sampled row around the boundary
(relative deviation under 1e-6, card 3, 2026-09-26 00:20 UTC).

**What the gate said about a correct kernel**: "kernel defect". An instrument that compares a
band against the whole cannot tell a wrong kernel from a streamed one, and its FAILED reads as
the doctrine's "do not certify around it".

**Repair.** The certifier's oracle is the oracle of THE LAUNCH, from the kernel's own named
operands (`autotune_certify.launch_oracle`, the runtime screen's `screen_oracle._mm` brick,
row-windowed on the launch's M) - band-agnostic by construction, one brick for both instruments;
a later launch of an already certified key inside one wrapper call runs the chosen
configuration; the proof records the launch count. Gate
`tests/unit/kernels/test_the_certifier_measures_the_launch_it_sees.py`: with the band door
lowered so a (256 x 32) product streams in two bands, red on 0aeef1b0, green after. The key
certified at once (deviation 7.4e-7, 17 of 17 accepted).

**The lesson, in one line.** An oracle belongs to the launch it judges: compute it from what the
kernel was handed, never from what the caller was asked for.

### 111 - the matrix's mechanical check read a video's bytes and never its size

`tools/regression_matrix.py` writes, for every cell with an artefact, the mechanical half of R29:
degeneracy and geometry for an image, emptiness for text - and for a video, the path and the byte
count. SANA-Video_2B_720p_diffusers on a 32 GB V100 (lazy_sequential) wrote an 81-frame video of
**160x64** for a 1280x512 request, in the compiled engine and in triton-sequential alike; both rows
read `rc 0` with a size in bytes (queue-6 smoke on card 3, 2026-09-27 03:10; the zero3 branch's
proof on cards 2 and 3, 04:14 and 04:33). The fault was seen only when a judge opened the file.

**What the gate said about a wrong video**: nothing. A check that never reads a dimension cannot
see a fault whose whole signature is a dimension.

**Repair.** `judge_artefact.video_degeneracy` reads the size and frame count (imageio, the engine
python's own I/O) and three sampled frames; the row names a geometry that is not the request's and
a video whose sampled frames are one flat colour. Gate
`tests/unit/tools/test_a_video_row_checks_its_size_against_the_request.py`: 3 red on the old
check, green after; on the real artefact it reads `geometry (64, 160) is not the requested (512, 1280)`.

**The lesson, in one line.** A mechanical check covers every output kind the matrix writes, or it
is a green light for the kind it skips.

### 112 - the lattice test checked its own copy of the snap, and the copy encoded the defect

`tests/unit/prism/test_a_tiled_extent_lands_on_the_profile_s_lattice.py` asserted the tile-lattice
rule on a helper `_snap` defined in the test file - `max(unit, (v // unit) * unit)` - never on
`PrismSolver._spatial_component_tiling`. Its fourth cell pinned `_snap(15, 16) == 16`: "the floor is
one unit". The solver carried the same expression, and that floor was the defect: CogVideoX-2b and
CogVideoX-5b-I2V at 352x720x49 on a 16 GB V100 sized a 12-latent VAE tile under the 12 288 MB rung,
the snap raised it to 16 - over the 4.80 GB tile budget - the function returned None and the plan
sent the VAE to the host, 45 minutes of CPU decode per cell (regression matrix, 2026-09-26/27; found
live with `NBX_PRISM_TILE_DIAG=1` on card 1, 2026-09-27 02:41). Offline plans read no vendor lattice
and tiled on the card, so every reproduction without a card disagreed with the rack.

What the test would have done with the code wrong: pass - it never called the code. The solver's own
cell now exists (`test_a_tile_below_the_lattice_keeps_its_size.py`: the live figures, lattice 16,
tile 12 kept; red on dd4e5e0d), and the helper mirrors the corrected rule with a pointer to it.

**The lesson, in one line.** A test that re-implements the rule it guards guards the re-implementation.

### 113 - the certifier's unified-memory flag was tested on a stub whose method the real class does not have

`a-unified-certifier-counts-the-host-copies` (8d7c6735) read the certifying device's memory kind
with `dev.has_unified_memory()`. `DeviceSpec.has_unified_memory` is a `@property`: on every real
hardware profile the call raised "'bool' object is not callable" before the first key. The gate
built the device as a `SimpleNamespace` whose `has_unified_memory` was a lambda - callable, as the
code assumed - and was green against that stub only. Found by the Mac's certify run on the branch
(Apple M4 Pro, 2026-09-27 07:03:50), which died at start.

**What the gate said about code that cannot run**: pass. A stub shaped by the code under test
agrees with the code under test.

**Repair.** The code reads the property; the gate builds a real `DeviceSpec(unified_memory=...)`
and is red on 8d7c6735 ("'bool' object is not callable"), green after.

**The lesson, in one line.** A test double of a project class is built from the class, never from
the call the code happens to make on it.

### 114 - the two-writer test wrote only keys the two classes did not share

The 2026-09-21 repair of two certifiers writing one kernel file (one per memory class, two cards)
merged the file BY KEY: the disk's entries were added where the writer had none. Its gate wrote
four keys, two per writer, all distinct - green. But a key both classes hold is one entry, a
primary and its class variants, and the writer's copy of it, read at the start of its pass, won
whole. On 2026-09-28/29 the 16 GB GEMM pass rewrote `baddbmm_kernel.fp32.json` after each of its
keys for two hours: the 32 GB card's variant of eleven shared keys was absent from every
checkpoint commit from 23:00 to 00:32, and the 32 GB card re-certified the same eleven on every
pass (passes 8-11, a different winner each time).

**What the gate said about the lost variant**: pass. It never gave two writers the same key.

**Repair.** The writer places only what it just proved into the file as it stands under the lock
(`file_certification`, the one placement rule); nothing it read earlier is written back. The gate
now has the shared key, a stale writer and the other class's variant between its reads: red on
the key-level merge, green after.

**The lesson, in one line.** A merge is tested where its inputs overlap; disjoint inputs prove a union.

### 115 - the unbound-name walk counted a nested function's parameters as the outer function's names

**Gate**: `tests/unit/cli/test_a_command_reads_no_unbound_name.py`, first version (2026-09-29,
never landed): an AST walk of each function in `cli/commands/run.py` for names read and bound
nowhere.

**What it was for**: extracting `request_input_config` out of `cmd_run` left three reads of
`height`, `width` and `num_frames` behind; every video request died at its inputs with NameError,
while `--explain-plan` - which returns before those lines - stayed green over 196 plans.

**What the gate said about the injected defect** (the restoring line removed): pass. The walk
added every nested function's and lambda's parameters to the enclosing function's bound set, and
a helper inside `cmd_run` takes `height=`/`width=` - so the three reads looked bound.

**Repair.** Python's own scoping answers the question: `symtable` resolves each read, and a read
resolved to the module level where nothing defines it is reported. Red on the injection, naming
exactly the three; green restored.

**The lesson, in one line.** A scope question is answered by the language's scope table, not by a
walk that flattens scopes.

### 116 - a container stub that answered what the real container never does

**Gate**: `tests/unit/prism/test_the_plan_prices_every_cache_its_decoder_opens.py`, first version
(2026-09-29, never landed): the plan prices a next-token-diffusion decode cache and an image-AR
guidance batch, on a stub container.

**What it was for**: Prism priced no cache for VibeVoice's two-context decoder (714 MiB) and
one sequence for Janus's two.

**What the gate said**: green, six of six - while the plan comparison over 49 containers x 2
rungs came back 98/98 unchanged. The stub's `get_topology()` returned the topology; the real
container's is the deprecated alias of `get_graph()` and returns None on every plan, so the
solver's reads through it (the new rule, and its own image-VQ detection since whenever it was
written) saw no flow at all.

**Repair.** The stub is the real container's shape: the topology on disk in its cache,
`get_topology()` returning None; the solver reads the flow through its own `_flow_topology`. Red
with the alias restored, green after; the plan comparison moved.

**The lesson, in one line.** A stub proves the code against the stub; the measurement over the
real objects is what found it.

### 117 - a class-level patch flagged done made two of three cases compare the vendor with itself

**Gate**: the build-side proof that a video VAE's one-pass encode equals the vendor's chunked
encode, first version (2026-09-29, never landed), parametrized over three frame counts.

**What the gate said about the injected defect** (frame 0 dropped from the pass): red at the
first count, GREEN at the other two. The patch installs itself on the class and flags the class
done; the next case's patcher returned early on the flag, the case's "patched" call ran the
vendor's own method, and compared it with itself.

**Repair.** Each case restores the vendor classes (method, flag) and asserts the patch is in
place before comparing; the proof then runs in a fresh process per library release. Red at all
three counts on both injections.

**The lesson, in one line.** A parametrized proof of a global patch must prove the patch was
applied in every case, not only in the first.

### 118 - a test asserted the placement floor on the request's own extents as if it were the rule

**Gate**: `tests/unit/prism/test_symbol_map_names_its_hypothesis.py::test_the_declared_map_binds_time_to_time`,
its two placement assertions (`placement["s1"] == 9` for a 5-latent-frame request, `placement["s3"]
== 176` for a 64-column one).

**What the gate said about the defect**: green. The floor was written for a GUESSED binding - an
audio axis named `seq_len` taking the global text length (2026-08-10) - and the test pinned it on
frames and width, which the request states. The defect it protected was measured on 2026-09-29:
Wan2.1-VACE at 832x480 (the vendor's portrait size, built at 480x832) priced its width at the
build's 104 latent columns, the transformer 18.04 GiB instead of 10.41 for the same token count,
and the plan fell to cpu_streaming; Wan2.2-I2V's transformer, built at batch 3, was priced at 3
for the flow's CFG batch of 2 (12.26 GiB for 8.19) and fell to cpu_streaming at its vendor default.

**Repair.** The floor applies only to a binding that is not the request's or the flow's own
extent; `test_a_request_extent_is_priced_at_the_request.py` holds the swap, the fewer frames and
the flow's batch (red on either floor put back), and keeps the `seq_len` floor.

**The lesson, in one line.** A test that pins a safety margin on every axis turns the margin into
the rule; pin it on the case it was written for.

### 119 - a cell pinned the estimator's figure as "the measurement", and the figure held a phantom

`test_the_LM_and_its_head_together_exceed_the_Macs_rung` (register 104's repair) asserted that
MiniCPM-o's `llm.model` + `llm.lm_head` are 16 516.2 MB, "over the Mac's 16 384 MB rung before any
cache", and called it the measurement the SUM rests on. The figure came from the profiler, and
1 192 MB of it was the head's TRANSPOSED WEIGHT counted as an activation: `aten::t` on a parameter,
which the sequences remove at bind time (`_eliminate_weight_transpose_ops`) and the Triton `mm`
reads through its strides. On that engine nothing allocates it. The arena's own record had said so for two weeks (2026-09-22,
Qwen3-Coder-30B: "593.5 MB memory_pool ComponentArena (lm_head)" - the weight, once).

**What it did while the figure was wrong**: green, and it certified the phantom - any repair of the
estimate turned the "measurement" red. On the Mac the same phantom streamed orpheus-3b (927 MB of
"activations" for 7 MB of logits; 196 s for 16 tokens) while 7 241 MB of weights fit whole.

**Repair** (2026-10-04, `profiler.weight_transposes_read_in_place`, read by the placement estimate
for the Triton engines; the compiled estimate keeps the bytes until its fp32 operand copy is
measured, and the layer partitioner keeps them as the cost of a cut). The pair is 15 179 MB on
triton, under the rung; the cell now pins what does exceed it -
everything the vlm flow keeps with the pair (17 856 MB; the flow declares no phases) - and that the
flow declares none, so it is re-read the day it does.

**The lesson, in one line.** A figure the planner computed is the planner's claim; a cell that
calls it a measurement must hold a byte someone read off the device.

### 120 - a test replaced the flag reader, so it could not see that the census never registered the flags

(119 is taken on `a-component-over-the-rung-streams-inside-itself`.)

**Gate**: `tests/unit/prism/test_the_plan_binds_what_the_flow_runs.py::test_the_vace_control_encoder_runs_the_pair`.
It monkeypatches `registry_flags.get_component_flag` to answer `vace_control_conditioning = True`.

**What the gate said about the defect**: green. The real reader answers from `nbx.component_flags`, a
table filled only when a container is opened. The run opens the container; the derived census builds
`FlowBindings` without opening it, so every flag read through the bindings answered its default.
Wan2.1-VACE's control encoder was keyed at batch 1, while the run feeds it the (inactive, reactive)
pair at batch 2. The miss was measured by the Mac's zero-miss gate (2026-10-04 19:19,
`aten.convolution::0`, conv2d_forward (2, 3, 162, 162, ...)). `zero_pad_embeddings` in `text_axes` was
read the same way.

**Repair.** `FlowBindings` registers the flags of the topology it is built from.
`test_the_flow_bindings_read_their_containers_flags.py` keeps the real reader and an empty table. It
goes red when the registration is removed.

**The lesson, in one line.** A test that replaces the reader proves the rule, not that the rule
reaches its data; keep the real reader and starve its table.

### 506 (was 115 - renumbered, see note) - the re-prove flag's help promised a serving the runtime refuses

`neurobrix autotune certify --reprove-generator` said, until `a402d364` (2026-09-28 19:29 CEST),
that a proof made under another code generator "stays correct and served meanwhile". The runtime
does the opposite and says so at every run under a new generator (`kernels/autotune_certified.py`,
the generator door): "a configuration is a property of the compiler that produced it" - the entry
is not served, the shape sweeps at runtime and lands in the local replay cache. Measured on the
Mac after the `adbf6e84` bump landed: the 30 keys the 17:01 re-prove pass refused (24 witness
drifts, 6 price-door) swept at runtime in every Triton cell that reached them (six of the 24
cells of each gate carried "no certified setting"), and 545 of the two "served" gates' 1 400 key
uses came from the replay cache, keyed by architecture without the generator. Nothing checked the
help text against the door; it was read as a fact by the person who queued the gate.

**What would have caught it.** Prose that states a serving, a cost or a neutrality is an
assertion like an `assert`: either a test pins it or the sentence says it is unverified. Here the
door's own test (`test_autotune_certified_directory.py`) proved the refusal; the help text lived
beside it unread. The fix states the runtime's rule and the `NBX_AUTOTUNE_ANY_GENERATOR=1`
override in the help; the RED LINES of 2026-09-28 20:06 (release-decisions) make the runtime's
door the only truth: a confirmation run is certified-only, and a miss is an error, never a sweep.

### 121 - a proof run counted a pass's rewrite lines without turning the pass's print on

The campaign script that compares each rewritten container's output with its staged reference
(2026-10-04, `pw.sh` in the rack's workshop) wrote `[CBX] lines N` on every row, read as "the
compiled sequence's cross-branch compensation rewrote nothing on this model". The count was a
`grep -c '\[CBX\]'` over the run's log; the engine prints a `[CBX]` line only under
`NBX_CROSS_BRANCH_DIAG=1` (`compiled_sequence.py`, the pass's own diagnostic), and the script
never set it. Every row read `[CBX] lines 0`, including the Sana_1600M_4Kpx_BF16 row whose vae
`view::31` the pass does rewrite.

**What the gate said about a rewrite**: nothing. Measured on CPU on the pass's tree with the two
fixtures of `test_an_unstamped_graph_is_refused_and_no_literal_is_rekeyed.py` (Sana's vae view,
Ming's GQA expand and merge): with the flag unset the pass rewrote three literals and the log held
0 `[CBX]` lines; with `NBX_CROSS_BRANCH_DIAG=1`, the same three rewrites printed 3.

**Repair.** None owed to the script: the pass was deleted (the compiled sequence re-keys no
literal; a graph not written at the symbolic fixed point is refused by name at load), so there is
nothing left to count. The rows' `[CBX] lines 0` are void as evidence; each container's verdict
rests on its output, judged from outside.

**The lesson, in one line.** A count of a diagnostic's lines measures the diagnostic's switch
before it measures the event; prove the count non-zero once on a case that must print.

### 122 - the gate's plan differential compared a list of plan fields that left out the KV cache

**Gate**: `tools/gate_scope.py` `plan_differential`, fed by `tools/gate_scope.yml` `planner.plan_fields`. A
planner change is judged by the plan each cell receives (old tree against new tree), but only on the
listed fields. `kv_cache`, `deferred_drain_cliffs`, `layer_stream_chunks`, `expert_working_set` and
`cpu_ram_mb` were absent from that list, though `core/prism/solver.plan_record` emits all five. The views
it caches (`~/nbx/tmp/gate_scope/plans`) were keyed by tree and command, not by the field
list, so adding a field would have reused the old views without it.

**What the gate said about the defect**: 0 cells. Found 2026-10-16 on the rack: the state engine's
step 1 (`a-container-declares-the-state-it-keeps`, landed e83b3d1e2 at 08:44) moves whisper's KV cache
plan from 576 to 448 positions (the declared window). Its gate (`gate_statep`) scoped "16g 0 cells,
32g 0 cells" over 20 changed planner units and landed on a clean tally of nothing. It surfaced by
contradiction: the branch's own proof had measured the 576 -> 448 change.

**Repair.** Branch `the-gate-sees-the-kv-cache-plan`. The five fields are compared, and the list of
what the record says ABOUT the choice (`why`, `candidates`, `refused`, `unified_rungs_tried`) is named
in `planner.explanation_fields`. The cached view's key carries the field list.
`tests/unit/tools/test_the_gate_compares_every_decision_the_plan_carries.py` builds a plan with every
optional section and refuses any key that is neither compared nor an explanation. It also proves that a
longer list never reuses a shorter list's view. On the old code it fails naming the five fields, and
"DID NOT RAISE" for the reused view. The scope over 30189a577..e83b3d1e2 rerun with the fix names
4 cells (32g: whisper-large and whisper-large-v3-turbo, native and triton). They ran on main and were
judged afterwards.

**The lesson, in one line.** A differential over a hand-kept list of fields proves only those fields;
derive the list from the record or refuse what it leaves out.

### 123 - the fingerprint's one door was tested while neither engine walked through it

**Gate**: `tests/unit/runtime/test_the_fingerprint_hashes_the_whole_tensor.py`, three cells on
`core/runtime/fingerprint.hashed_span` (written 2026-09-21: the op-output fingerprint hashes the whole tensor
unless a cap is asked for by name). The cells called the function directly. Neither engine did: the ATen
sequential loop (`graph_executor`) and the Triton sequence each read `NBX_OP_FINGERPRINT_CAP` themselves with
an 8 192-byte default, so the instrument went on hashing the prefix the owner had voided.

**What the gate said about the defect**: green for five weeks. Found 2026-10-29 by the engine-slim scan, which
reported `hashed_span` dead: nothing outside the tests called it.

**Repair.** Both paths call `hashed_span`. Its unused `cap` parameter went too, so the environment is the only
way to ask for a cap. A fourth cell refuses any engine file but the door that reads the variable, and requires
both paths to import the door. On the old code it fails naming `core/runtime/graph_executor.py` and
`triton/sequence.py`.

**The lesson, in one line.** A test of a helper proves the helper; prove that the callers use it, or the door
is a drawing of a door.

### 124 - the arena instrument measured the pool's reuse, not the component's need

**Instrument**: the allocator window around a component's first Triton run (branch `arena-observation`,
`core/prism/arena_observation.py`, written 2026-11-07 for "voie B": observe the arena factor on the user's own runs):
the hold is the window's peak minus its start, compared with the walk Prism priced for the component. It was the
measurement a price law "hold = a + b x walk" was to be fitted from.

**What it said**: ratios from 0.16 to 70 on the same machine (2026-11-08, V100 32 GB, entry point, certified-only):
TinyLlama's hold rose 102 -> 652 MB for walks 2.4 -> 97 MB with slopes 1.7 / 9.7 / 5.1 between neighbours; Real-ESRGAN's
hold flattened near 2.4 GB; Flex.1's transformer "held" 68 MB for a 414 MB walk. A fit would have produced numbers.

**Why it is blind**: the window opens on a pool that the components run before it already grew and freed. A later
component reuses that memory and its window sees almost nothing; an early one pays the pool's growth for everyone. The
figure is a property of the run's ORDER, not of the component - so a law fitted on it would have been a law of the
order the measurement happened to take.

**Repair.** No price law on this instrument. The measurement is redone against a fresh pool per component (its own
process or a reset pool), each component alone, before any fit (the supervisor, 2026-11-08 10:30).

**The lesson, in one line.** A delta inside a shared pool measures the neighbours as much as the subject; isolate the
subject before you fit it.

### 125 - the serve cell judged three identical requests; a served MoE whose later turns came back empty passed it

**Instrument**: `tools/gate_serve_cell.py`, the gate's SERVE cell since 2026-11-11: one daemon, three identical streamed
chat requests, RED when one fails or the third is more than 1.5x slower than the first. It was built after two defects
of the served mixture-of-experts path that only a daemon's later requests could see, and it caught them.

**What it said**: GREEN on the published 0.6.8 (Qwen3-Coder-30B-A3B, one 32 GB card): three right texts at the first's
speed. On the same server a conversation - each request adding the last answer and a new user turn - answered turns
1-2 right and 3-5 EMPTY (2026-11-12, measured; the same requests with the decode replay off answered all five right).

**Why it is blind**: three identical requests continue the cached conversation by ONE row each (the session matches all
but the last position). The defect lived only where a turn brings more than one new row after a decode the replay ran:
the experts store's host residency took the card's slots back without seeing what a replayed step had moved. An agent's
every turn after the first is such a turn; the cell's requests never were.

**Repair.** The cell now holds a five-turn conversation after its three requests, then the same conversation on a
second daemon whose replay is off (`tools/serve_without_replay.py`), and is RED when a turn answers nothing or not the
oracle's text. Seen failing on the deliberate injection: the tree before the fix (317d5af35), RED "turn 3 of the
conversation answered nothing with the replay"; GREEN on the 0.6.9 freeze (b98af9fc3), the five turns read.

**The lesson, in one line.** A cell that repeats one request tests the path a repeat takes; the user's path is the
conversation, so the cell must be one.

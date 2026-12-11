import io, os, sys

P = r"E:\poc\src\kjacket\step3c_reducer.py"
raw = io.open(P, "r", encoding="utf-8", newline="").read()
orig = raw
log = []
log.append("INPUT_BYTES=%d" % len(raw))
log.append("INPUT_LINES=%d" % raw.count("\n"))

FORK = (
    "        # FOLD A (user-approved): fork on the LENGTH of the voxelized\n"
    "        #   beyond region - it alone is the verified discriminator on\n"
    "        #   the REAL unit clouds. Clean sharp cone tip voxelizes with a\n"
    "        #   SHORT beyond (VERIFIED: clean prints NO far_q/ratio line at\n"
    "        #   all - both clean sides print ONLY 'run 80.8 ~ line_edge'\n"
    "        #   with no ramp/ratio fork, i.e. len(zfar) <= 3; stubs DO\n"
    "        #   print far_q/ratio lines -> len(zfar) > 3). A clean tip that\n"
    "        #   still sharp-ramps AT the extreme = line_ext (extrapolated\n"
    "        #   ramp height at z_out). So: short beyond (<=3, no settled\n"
    "        #   run past it) -> it IS the sharp clean tip -> return line_ext\n"
    "        #   (tip-extend). Long beyond (stub plateau settles flat) ->\n"
    "        #   existing far_q ratio gate below runs.\n"
    "        if len(zfar) <= 3:\n"
    "            _dbg(f\"end side={side:+d} short-beyond tip-extend line_ext={\n"
    "                line_ext:.1f} (len(zfar)={len(zfar)}: voxelized beyond too\n"
    "                short to settle, sharp clean tip ramps to extreme)\")\n"
    "            return line_ext\n"
)

OLD_ONE = "        if ratio >= 0.955:\n"
OLD_BAND = "        if 0.950 <= ratio <= 1.045:\n"
OLD_MIX = "        if ratio >= 0.955:\n"

def apply(site, label):
    global raw
    if site in raw and FORK in raw[: raw.index(site)]:
        log.append("FORK_ALREADY_PRESENT (%s)" % label)
        return
    if site in raw:
        raw = raw.replace(site, FORK + site, 1)
        log.append("APPLIED_FORK_A @%s" % label)
    else:
        log.append("MISSING_SITE %s" % label)

any_gate = False
for site, label in ((OLD_ONE, "one-sided"), (OLD_BAND, "band"), (OLD_MIX, "mix")):
    if site in raw:
        any_gate = True
        apply(site, label)
if not any_gate:
    log.append("NO_GATE_FOUND_AT_ALL")

out = io.open(P, "w", encoding="utf-8", newline="")
out.write(raw)
out.close()
log.append("OUTPUT_BYTES=%d" % len(raw))
log.append("OUTPUT_LINES=%d" % raw.count("\n"))
jo = " | ".join(log)
if len(log) >= 351:
    jo = jo[:3000] + " ...(trunc)"
sys.__stdout__.write(jo + "\n")
sys.__stdout__.flush()

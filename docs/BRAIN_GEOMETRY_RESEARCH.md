# FAIE brain-inspired bounded-memory research — 2026-11-16

User direction: use neuroscience and an egg-like geometric structure to build
more capable memory in reusable state. This is a research direction, not an
implemented brain, trained semantic memory, compression result or engine feature.

## What the primary literature establishes

Shapson-Coe et al., *Science* (2024), reconstructed about 150 million synapses
in a roughly cubic-millimetre human cortical sample. The imaging/reconstruction
dataset is about 1.4 PB. This is anatomical data, not a runnable human mind or
an estimate that a mind requires 1.4 PB. Biological neurons/synapses and LLM
parameters are different units. The study notes sample pathology caveats.
[Paper](https://doi.org/10.1126/science.adk4858)
[Accessible paper PDF](https://dmg5c1valy4me.cloudfront.net/wp-content/uploads/2024/05/09142702/science.adk4858.pdf)

MICrONS, *Nature* (2025), links functional observations with dense wiring in a
mouse visual-cortex sample. Ding et al.'s companion analysis reports preferential
connectivity among neurons with similar responses within and across areas.
Our proposed engineering inference is to test selective links between related
representations, rather than copying every biological connection or equating
structural proximity with semantic identity.
[MICrONS paper](https://doi.org/10.1038/s41586-025-08790-w)
[Wiring-rule paper](https://doi.org/10.1038/s41586-025-08840-3)

Benna and Fusi, *Nature Neuroscience* (2016), model memory consolidation using
interacting processes with different timescales. Their results motivate testing
fast adaptation alongside slower retention under interference. The theoretical
scaling depends on the model assumptions; it is not unlimited lossless storage.
No source implementation has been copied into FAIE.
[Paper](https://doi.org/10.1038/nn.4401)
[Accessible paper PDF](https://www.gatsby.ucl.ac.uk/~pel/tnlectures/papers/benna_fusi.pdf)

Hahn et al., *Journal of the Royal Society Interface* (2017), measured eggshell
compression under distributed loading and analysed geometry/material effects.
Ostrich eggs reached loads above 5,000 N in their setup. The user's three-ton
demonstration has not been identified or verified; specimen and load conditions
matter. Shell mechanics do not establish a computational storage or intelligence
gain from arranging data in the same shape.
[Primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5310731/)

## Proposed independently implemented experiment

Use a fixed-size arena of representation slots and bounded sparse edges. Keep
fast mutable state and slow consolidated state in explicitly budgeted regions.
Measure whether consolidation preserves useful old associations without
preventing factual corrections or learning new ones. Do not add a hidden,
unbounded dictionary or replay history outside the measured budget.

Arabic representation must distinguish root, pattern, inflection, contextual
sense, negation, named entities and exact surface bytes. Relations are typed and
may cross languages/modalities. Root sharing supplies candidate links; it does
not prove two words mean the same thing. A real semantic space needs training
and held-out evaluation. A three-letter hash or hand-authored demo is not that.

The geometry is a separately ablated placement/routing policy. Candidate layouts:
flat, sphere, and tapered egg-like shell. One explicit egg parameterization is
z in [-1,1], r=sqrt(1-z*z)*(1+taper*z), x=a*r*cos(theta),
y=a*r*sin(theta), Z=c*z, with |taper|<1. This describes placement only; it neither
compresses the stored values nor creates learned meaning. Relate placement to
measured co-activation/semantic neighborhoods rather than arbitrary letter IDs.

An illustrative budget is:

    total bytes = node state + sparse edges + fast/slow variables
                + geometry/index metadata + exact payload arena + scratch

All terms count. Report host RSS and GPU process memory separately from explicit
buffer capacity. If exact payloads spill to disk, count disk growth and I/O;
do not call that unlimited fixed-size memory. More retention can be achieved
by exploiting structure, sharing, selective replacement or lossy consolidation;
the losses must be measured explicitly.

## Frozen evaluation before implementation promotion

1. Match total bytes, numeric precision, input/update stream, query set and
   operation budget across layouts and consolidation policies. Compare against
   flat exact storage/lookup and a bounded eviction baseline.
2. Separate development data from held-out Arabic morphology/sense cases,
   cross-language/code cases and contradictory/updated facts. Include ambiguous
   roots and distinctions lost by removing diacritics or folding letters.
3. Report old/new recall, false associations, correction accuracy, interference,
   generalization and abstention. Plot retention versus updates beyond capacity.
4. Compare flat versus sphere versus egg with the same learned representations;
   compare consolidation on/off separately. Include topology-preserving
   coordinate relabeling: a cosmetic redraw must not be credited as a gain.
5. Measure retrieval p50/p95 latency, memory traffic, bytes and joules per correct
   answer on the actual hardware. Geometry must affect executable indexing or
   placement to support a hardware claim. No timing or energy result exists yet.
6. Keep only a policy that improves a predeclared task metric at the same byte
   budget without unacceptable regression in correction/recall/latency. Repeat
   the accepted gate twice before integrating with inference or training.

No egg topology, consolidation module, model-weight update or learned Arabic
semantic representation was deployed during this research pass. Next implement
the fixed-budget arena and baseline first; geometry is an experimental variable.

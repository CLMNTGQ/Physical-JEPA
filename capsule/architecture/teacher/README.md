# Can a teacher change what a capsule remembers?

**A teacher can improve a forecast yet leave the code unchanged in a distance-based writer.** We tested these two effects separately. Preserving the geometry of every observed support change helps one neural predictor. For a writer that groups objects by distances between fitted responses to common partners, the same constraint removes the teacher's ability to choose a different grouping.

[Proofs and figures, pp. 38–43](../Capsule-JEPA.pdf) · [Study design](PROTOCOL.md) · [Fixed-packet analysis](ATTRIBUTION.md) · [New-object design](ALLOCATION.md) · [Next test](../../../nextstep.md)

## Predict a change before the two objects meet

Write each object's message from two local readings. Discard these readings before opening. Given two messages and a command $q$, predict an eight-dimensional future $Y$. For two bodies and two supports, the interaction is

$$
D_q=Y_q(b,s)-Y_q(b,s')-Y_q(b',s)+Y_q(b',s').
$$

This asks whether switching support has the same effect under both bodies. The score is the **mean of the six worlds' maximum Euclidean errors** in $D_q$. Each maximum covers 36 contrasts, two held blocks and two new commands. Lower is better. Errors are normalized by a training RMS. The decision also protects signed support changes and both blocks individually.

The [fixture](fixture.py) exposes the four generating attributes to **all** methods. Its law combines a tensor product and a nonlinear response. This favors a ridge predictor on products of the attributes. The study tests finite vector prediction under known input assumptions. Neither sensor data nor physical measurements enter. The same six worlds serve both layouts, so the two columns are dependent. The twelve bodies and twelve supports are partitioned into blocks of four. In each layout we observe 112 pairs at three commands. The 32 held pairs occupy two blocks with separate bodies or the same bodies. Commands $-0.5$ and $0.5$ are unseen in training.

## 1 · What did the target repair?

A full-rank additive teacher can suppress every interaction. Squaring an additive response can also invent one. With $P$ subtracting the mean over observed supports per body and command, let $Z$ be the detached teacher and $Y$ the observed vector. The [projected target](target.py) is

$$
T=(I-P)Z+PYQ,\qquad Q=UV^\top,\qquad (PY)^\top PZ=U\Sigma V^\top .
$$

One orthogonal map serves all commands. Proposition 23 shows this is a closest target preserving the joint Gram matrix of support changes. It explicitly reuses the measured changes. Its benefit cannot by itself establish the value of a learned representation.

[Precommitted protocol](PROTOCOL.md) · [Prediction digests](sealed.json) · [All scores and paired decisions](results.json) · [Training](train.py) · [Scoring](score.py)

| Five bits per role, primary reader | Separate bodies | Shared bodies |
| --- | ---: | ---: |
| EMA target with selected margin | 6.892 | 7.443 |
| Projected EMA with selected margin, primary candidate | 5.743 | 5.099 |
| Projected EMA without margin | 5.147 | 5.420 |
| Projected EMA with generic margin | 5.203 | 6.221 |
| Projected frozen teacher with selected margin | 4.833 | 5.447 |
| Direct future with selected margin | 4.628 | 6.080 |
| Fixed signs and ridge | 3.546 | 4.073 |
| Local grouping and ridge | **0.663** | **0.808** |

Projection wins against unprojected EMA with the same margin in five of six worlds in each layout. The reductions are 16.7% and 31.5%. A second readout fitted on training predictions gives 15.7% and 14.9%. **The primary comparison fails.** The selected margin also fails its two-layout check. No tested width passes against the simple controls. At three bits the candidate scores 6.441 and 6.341 against 2.851 and 2.484 for local grouping. At sixteen bits the selected margin passes its separate attribution test only with shared bodies under the primary readout.

## 2 · Could a different reader rescue the same messages?

In this [retrospective audit](attribute.py), give an unrestricted table access to the held answers. It must still give one answer per ordered message pair and command across both blocks. Proposition 24 projects the observed interactions onto the attainable column space. This gives an exact decomposition for squared error and two lower bounds for the worst error. The bounds match a feasible upper bound within $10^{-8}$ in all twelve primary panels. Separately, a deployable reader swap uses only fitted coefficients and the mean local attributes of objects carrying each code.

| Same five-bit candidate messages | Separate bodies | Shared bodies |
| --- | ---: | ---: |
| Original learned reader | 5.743 | 5.099 |
| Frozen ridge reader with centroid lookup | 3.372 | 2.999 |
| Best possible reader given the answers | 2.417 | 2.628 |
| Fraction of pooled squared error irreducible at fixed codes | 12.3% | 15.8% |

[All bounds and code counts](attribution.json) show why average and worst errors lead to different conclusions. Most squared error can in principle be removed after writing. A single pair of indistinguishable codes can still decide the worst case. Five bits allow separate messages for all twelve objects. The local rule uses this capacity in every primary panel. The neural candidate never distinguishes all objects on both sides at once. The limit applies to these specific messages.

## 3 · Can a learned metric improve forced compression?

[Six fresh worlds](ALLOCATION.md) · [Code assignment](allocation.py) · [Frozen predictions by digest](new_seal.json) · [All scores](allocation.json)

At three bits, twelve objects must share eight messages per role. Estimate each object's signature from four common partners at three commands. Center over partners and regress the signatures on local attributes with an intercept. For slope $A$, use $G=AA^\top$ to measure distance. A subset dynamic program minimizes total within-group squared distance over every partition into eight groups. At deployment only the object's own attributes enter its nearest-centroid rule. All centroid comparisons use one common frozen ridge predictor per world and layout fitted on uncompressed training attributes.

**Corollary 25.** With the projected teacher the offsets vanish under centering and the regression intercept. Right multiplication of $A$ by an orthogonal matrix leaves $G$ unchanged. Consistent tie breaking gives the same packets as direct signatures, including for unseen objects. [The implementation](new_seal.py) checks exact equality of both roles' bytes and predictions before scoring.

| Source of grouping | Known, separate | Known, shared | New, separate | New, shared |
| --- | ---: | ---: | ---: | ---: |
| Raw EMA signatures | 2.498 | 2.766 | 6.545 | 6.955 |
| Frozen random signatures | 2.550 | 2.348 | 7.254 | 7.805 |
| Projected or direct signatures | 2.316 | 2.469 | 6.733 | 6.468 |
| Local Euclidean distance | **2.243** | **2.277** | **6.445** | **6.435** |

The new population replaces both roles under each original law. No fitting or dictionary update uses the new population. Raw EMA loses all four comparisons on the mean maximum. The simple greedy and exact local rules give identical scores here. The original learned model and a reader swap are also reported. For this diagnostic swap only, unseen bit patterns decode to the mean training attributes of that role.

**How much must a metric change?** Proposition 26 gives the exact relative spectral distance to a tie for a positive definite metric and unique optimum. The [independent enumeration](radius.py) checks all 159,027 partitions for each of twelve dictionaries. The [median radii](radius.json) are 5.07% for a fitted partition and 2.72% for new assignments with fixed centroids. The median of the smaller radius is 2.36%. A perturbation below that dictionary's radius leaves the corresponding finite decisions unchanged. Exceeding it permits a tie in some direction. It does not imply a gain or a change for an arbitrary perturbation.

## 4 · Which changes should the writer discard?

[Proposition 27, p. 43](../Capsule-JEPA.pdf) · [Two measurements](repeats.py) · [All four noise cases](repeats.json)

A separate algebraic example asks what can be gained by discarding differences that fail to repeat. Eight bodies have attributes $(a,b,c)$ in $\{-1,1\}^3$. Under support $s=\pm1$ the clean response is $s(a,0,0)$. A one-bit writer groups bodies to minimize the squared error of the measured signatures. Two measurements have different noise amplitudes on the two irrelevant axes. Every scalar blend puts the largest weight on a nuisance direction, even when its mixing coefficient can depend on the measurements.

The best possible reader of these codes has worst interaction error four. Crossing the two fitted slope matrices and clipping negative eigenvalues lowers its expected optimum to two. A separate weight on each coordinate gives exactly the same decisions. The cross matrix is unbiased under independent, zero-mean slope errors in fixed coordinates. Clipping is biased here. Sharing the same error between measurements destroys the raw guarantee.

All 127 nonconstant partitions up to label exchange were enumerated. The example concerns information accessible to an ideal reader. It contains no training, held-object transfer or evidence for a learned advantage. Include coordinate-wise averaging in the next test.

## Costs and scope

Each of the 36 initial settings uses 16 neural variants and four simpler controls. Each fit takes 168 full-batch Adam updates at rank five. The follow-up adds twelve fits. A neural prediction reads two packed messages, expands their bits and products and evaluates an action-dependent bilinear form. Three and five bits occupy one byte per object. Sixteen bits occupy two. We count shared numeric arrays in float64 separately.

| Across both roles | 3 bits | 5 bits | 16 bits |
| --- | ---: | ---: | ---: |
| Trainable neural weights and primary linear readout, bytes | 31,440 | 32,704 | 45,376 |
| Local grouping, centroids and ridge weights, bytes | 5,312 | 5,568 | 5,568 |
| Fixed signs and ridge weights, bytes | 4,800 | 4,800 | 4,800 |

The training-only teacher costs another 8,768 bytes when used. Signs use the first available attribute signs and a fifth magnitude threshold at 0.5 on the second attribute, leaving additional bits unused. The second study's metric writer adds up to 256 bytes for two dense four-by-four matrices to the three-bit centroid model. The identity metric can be implicit. The diagnostic reader swap retains the original writers and adds 4,800 bytes of coefficients and up to 768 bytes of centroids. These counts exclude key indices, normalization, optimizer state, executable code and storage overhead. Grouping and routing can differ in runtime even at equal packet width.

## Reproduce

From the repository root on Linux with Python 3.12, NumPy 2.3.5, PyTorch 2.8.0 CPU and ReportLab 4.4.10 for the figures, run

```bash
cd capsule/architecture/teacher
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m unittest -q test_teacher
```

For the full replay, stay in this directory. The scripts rebuild temporary forecast arrays from the fixed seeds. Both scorers require exact digests before obtaining held responses. Bitwise replay can depend on the numerical libraries and CPU. The checked-in files retain digests and per-world scores.

```bash
set -eu
out=$(mktemp -d)
echo "$out"
python seal.py "$out/base" --workers 6 > "$out/replay.log"
cmp "$out/base/sealed.json" sealed.json
echo "base forecasts and teacher records matched"
python score.py "$out/base" > "$out/results.json"
cmp "$out/results.json" results.json
python attribute.py "$out/base" > "$out/attribution.json"
cmp "$out/attribution.json" attribution.json
echo "scores and attribution matched"
python new_seal.py "$out/next"
cmp "$out/next/new_seal.json" new_seal.json
python new_score.py "$out/next" > "$out/allocation.json"
cmp "$out/allocation.json" allocation.json
echo "new forecasts, codebooks and scores matched"
python radius.py > "$out/radius.json"
cmp "$out/radius.json" radius.json
python repeats.py > "$out/repeats.json"
cmp "$out/repeats.json" repeats.json
python figures_teacher.py
```

The [parent instructions](../README.md#reproduce) build the note. For the next experiment see the [active plan](../../../nextstep.md). Sensor fitting, physical collection and robot transfer remain on hold.

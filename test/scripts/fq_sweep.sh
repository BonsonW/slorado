#!/bin/bash
# Fake-quant sweep: basecall with each fake-quant setting, align with minimap2, and write the identity
# (matches / alignment block length) of every alignment, as scripts/calculate_basecalling_accuracy.sh does.
#
# usage: test/scripts/fq_sweep.sh <all|layer|batch|wa|w8a8|rtn|gptq|quarot|ptq> <model> <reads.blow5> <ref.idx|fa> <outdir> [gpu] [n_gpus]
#   all    quantise tx*.qkv_proj, tx*.up_proj and tx*.down_proj together in every run
#   layer  quantise one layer type per run, in every transformer block (tx*.qkv_proj, tx*.up_proj or tx*.down_proj)
#   wa     weights and activations together, per layer type and on qkv/up/down at once: per-row weight scales (FQ_GRAN_W=row),
#          activation scales per row, per tensor or per group of 128 (FQ_GRAN); fp8 only
#   w8a8   RTN W8A8 with per-row scales for weights and activations (fp8_e4m3, fp8_e5m2), one layer type
#          per run and then qkv/up/down together
#   rtn    RTN weights and activations, no per-tensor scales: fp8_e4m3 and fp8_e5m2 with per-row scales (W8A8)
#          and mxfp8_e4m3, mxfp8_e5m2 and mxfp4 (32-element blocks), one layer type per run and then qkv/up/down together
#   gptq   as rtn, but on GPTQ models from test/scripts/fq_gptq.py: GPTQ_DIR=<dir> holding <format>__<layer set>
#          (e.g. mxfp4__tx_qkv_proj, mxfp4__tx3), GPTQ_FORMATS="mxfp4 ..." (default "mxfp4 fp8_e4m3").
#          The weights are already quantised in those models, so only activations are fake-quantised (FQ_TARGET=a).
#   quarot as rtn, with QuaRot-style rotation of the inputs and weights of the quantised layers (FQ_ROT):
#          QUAROT_DIR=<dir> holding one rotation dir per kind from test/scripts/fq_rot.py (e.g. full, block32),
#          QUAROT_ROTS="block32" (default; e.g. "full block32") picks the kinds, QUAROT_FORMATS="mxfp4" (default) the formats.
#   ptq    output dirs of test/scripts/fq_quarot.py (rotation, optionally GPTQ): PTQ_MODELS="<dir> ..."; each run is
#          named after its dir, runs <dir>/model with the slorado settings in <dir>/fq.env (FQ_TARGET=a, FQ_ROT, FQ_ROT_W=0)
#   batch  GPU batch size (-C) sweep of per-tensor activation scaling, whose dynamic scale spans the whole batch
#   gpu n_gpus  run every n_gpus-th run starting at run number gpu, on cuda:<gpu> (default: 0 1).
#   FQ_SWEEP_ONLY=<grep -E pattern>  only the runs whose line ("<run name> <format> ...") matches, e.g.
#               '^mxfp4_rotfull__tx3_wa ' (to place single runs by hand; with CUDA_VISIBLE_DEVICES for the device)
#               For 4 GPUs start four copies with gpu = 0, 1, 2, 3 and n_gpus = 4, same outdir.
#
# Each run writes <outdir>/<run>/{reads.fastq,reads.paf,identity.tsv,info.tsv}; <outdir>/none is the fp16
# baseline. Runs with an identity.tsv are skipped, so rerunning the same command resumes.
# Run from the slorado directory. minimap2 is test/tools/bin/minimap2, installed by test/extensive.sh.

set -e

die() { echo "Error: $*" >&2; exit 1; }
[ $# -eq 5 ] || [ $# -eq 7 ] || die "usage: $0 <all|layer|batch|wa|w8a8|rtn|gptq> <model> <reads.blow5> <ref.idx|fa> <outdir> [gpu] [n_gpus]"

MODE=$1
MODEL=$2
READS=$3
REF=$4
OUT=$5
GPU=${6:-0}
N_GPUS=${7:-1}

SLORADO=./slorado
MINIMAP2=test/tools/bin/minimap2
NTHREADS=$(( $(nproc) / N_GPUS ))

[ -x $SLORADO ] || die "$SLORADO not found, run from the slorado directory"
[ -x $MINIMAP2 ] || die "$MINIMAP2 not found, run test/extensive.sh once to install it"

# run <name> <format> <gran> <target> <layers> [slorado options]: basecall, align and score one fake-quant setting.
# An option model=<dir> replaces <model> for this run; rot=<dir> sets FQ_ROT (rotation, see fq_rot.py);
# env=<file> exports the FQ_* settings in that file (fq.env of an fq_quarot.py model) after the others.
run() {
    local name=$1 format=$2 gran=$3 target=$4 layers=$5 opts= model=$MODEL rot= envf= w
    for w in $6; do
        case $w in
            model=*) model=${w#model=} ;;
            rot=*)   rot=${w#rot=} ;;
            env=*)   envf=${w#env=} ;;
            *)       opts="$opts $w" ;;
        esac
    done
    opts=${opts# }
    local dir=$OUT/$name

    if [ -s $dir/identity.tsv ]; then
        echo "skip $name"
        return
    fi
    echo "[cuda:$GPU] $(date '+%F %T') run $name"
    mkdir -p $dir

    # 1. basecall
    export FQ_FORMAT=$format FQ_GRAN=$gran FQ_TARGET=$target FQ_LAYERS=$layers
    if [ -n "$rot" ]; then export FQ_ROT=$rot; else unset FQ_ROT; fi
    unset FQ_ROT_W
    if [ -n "$envf" ]; then set -a; . $envf; set +a; rot=${FQ_ROT:-}; fi
    $SLORADO basecaller -x cuda:$GPU $opts -o $dir/reads.fastq $model $READS \
        < /dev/null 2> $dir/slorado.log || die "slorado failed, see $dir/slorado.log"

    # 2. align
    $MINIMAP2 -cx map-ont --secondary=no -t $NTHREADS $REF $dir/reads.fastq \
        > $dir/reads.paf 2> $dir/minimap2.log || die "minimap2 failed, see $dir/minimap2.log"

    # 3. identity
    awk 'BEGIN { print "identity" } { print $10 / $11 }' $dir/reads.paf > $dir/identity.tsv.tmp

    # 4. run settings
    local n_reads=$(( $(wc -l < $dir/reads.fastq) / 4 ))
    printf "format\tlayers\tgran\ttarget\tn_reads\topts\tgran_w\tmodel\trot\n" > $dir/info.tsv
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $format "$layers" $gran $target $n_reads "${opts:-none}" ${FQ_GRAN_W:-$gran} $model ${rot:-none} >> $dir/info.tsv

    # identity.tsv is written last, so a run that was cut off is redone next time
    mv $dir/identity.tsv.tmp $dir/identity.tsv
}

# runs: one line per run, "<run name> <FQ_FORMAT> <FQ_GRAN> <FQ_TARGET> <FQ_LAYERS>"
runs_all() {
    L='tx*.qkv_proj,tx*.up_proj,tx*.down_proj'
    T=tx_qkv_proj_tx_up_proj_tx_down_proj
    echo "none none row wa *"
    # weight only
    echo "fp8_e4m3__${T}_w         fp8_e4m3   row    w  $L"
    echo "fp8_e4m3_tensor__${T}_w  fp8_e4m3   tensor w  $L"
    echo "fp8_e5m2__${T}_w         fp8_e5m2   row    w  $L"
    echo "fp8_e5m2_tensor__${T}_w  fp8_e5m2   tensor w  $L"
    # activation only
    echo "fp8_e4m3__${T}_a         fp8_e4m3   row    a  $L"
    echo "fp8_e4m3_tensor__${T}_a  fp8_e4m3   tensor a  $L"
    echo "fp8_e5m2__${T}_a         fp8_e5m2   row    a  $L"
    echo "fp8_e5m2_tensor__${T}_a  fp8_e5m2   tensor a  $L"
    # microscaling, weights and activations (OCP MX: one shared E8M0 scale per 32-element block, FQ_GRAN=block32)
    echo "mxfp8_e4m3__${T}_wa          mxfp8_e4m3  block32 wa $L"
    echo "mxfp8_e5m2__${T}_wa          mxfp8_e5m2  block32 wa $L"
    echo "mxfp4__${T}_wa               mxfp4       block32 wa $L"
}

runs_layer() {
    echo "none none row wa *"
    for t in qkv_proj up_proj down_proj; do
        L=tx*.$t
        T=tx_$t
        # weight only
        echo "fp8_e4m3__${T}_w         fp8_e4m3   row    w  $L"
        echo "fp8_e4m3_tensor__${T}_w  fp8_e4m3   tensor w  $L"
        echo "fp8_e5m2__${T}_w         fp8_e5m2   row    w  $L"
        echo "fp8_e5m2_tensor__${T}_w  fp8_e5m2   tensor w  $L"
        # activation only
        echo "fp8_e4m3__${T}_a         fp8_e4m3   row    a  $L"
        echo "fp8_e4m3_tensor__${T}_a  fp8_e4m3   tensor a  $L"
        echo "fp8_e5m2__${T}_a         fp8_e5m2   row    a  $L"
        echo "fp8_e5m2_tensor__${T}_a  fp8_e5m2   tensor a  $L"
        # microscaling, weights and activations (OCP MX: one shared E8M0 scale per 32-element block, FQ_GRAN=block32)
        echo "mxfp8_e4m3__${T}_wa          mxfp8_e4m3  block32 wa $L"
        echo "mxfp8_e5m2__${T}_wa          mxfp8_e5m2  block32 wa $L"
        echo "mxfp4__${T}_wa               mxfp4       block32 wa $L"
    done
}

# weights and activations together. FQ_GRAN_W=row is exported for this mode, so the gran column is the
# activation granularity only. One layer type per run (in every transformer block), then all three together
# (tx3). out_proj is left in fp16: it is a small share of the run time.
runs_wa() {
    echo "none none row wa *"
    for l in "tx_qkv_proj tx*.qkv_proj" "tx_up_proj tx*.up_proj" "tx_down_proj tx*.down_proj" \
             "tx3 tx*.qkv_proj,tx*.up_proj,tx*.down_proj"; do
        set -- $l
        for f in fp8_e4m3 fp8_e5m2; do
            for g in row tensor g128; do
                echo "${f}__wrow_a${g}__$1_wa $f $g wa $2"
            done
        done
    done
}

# RTN W8A8, per-row (per-output-channel) weight scales and per-row (per-token) activation scales.
# Formats in the outer loop so fp8_e5m2 (the expected negative example) runs last.
runs_w8a8() {
    echo "none none row wa *"
    for f in fp8_e4m3 fp8_e5m2; do
        for l in "tx_qkv_proj tx*.qkv_proj" "tx_up_proj tx*.up_proj" "tx_down_proj tx*.down_proj" \
                 "tx3 tx*.qkv_proj,tx*.up_proj,tx*.down_proj"; do
            set -- $l
            echo "${f}__$1_wa $f row wa $2"
        done
    done
}

# RTN, weights and activations: per-row fp8 (W8A8) and MX (block32), no per-tensor scaling.
# One layer type per run (in every transformer block), then all three together (tx3).
runs_rtn() {
    echo "none none row wa *"
    # the slow tx3 runs (all three layer types) first, so they land on consecutive GPUs instead of all on one
    for l in "tx3 tx*.qkv_proj,tx*.up_proj,tx*.down_proj" \
             "tx_qkv_proj tx*.qkv_proj" "tx_up_proj tx*.up_proj" "tx_down_proj tx*.down_proj"; do
        for f in "fp8_e4m3 row" "fp8_e5m2 row" "mxfp8_e4m3 block32" "mxfp8_e5m2 block32" "mxfp4 block32"; do
            set -- $f $l
            echo "${1}__$3_wa $1 $2 wa $4"
        done
    done
}

# GPTQ: same grid as rtn, each on the GPTQ model quantised on exactly that layer set. The weights are already
# quantised in those models, so only activations are fake-quantised here (FQ_TARGET=a), with the format's own
# scales (fp8 per row, MX block32). The slow tx3 runs come first so they spread over the GPUs.
runs_gptq() {
    [ -n "$GPTQ_DIR" ] || die "set GPTQ_DIR for mode gptq"
    echo "none none row wa *"
    for l in "tx3 tx*.qkv_proj,tx*.up_proj,tx*.down_proj" \
             "tx_qkv_proj tx*.qkv_proj" "tx_up_proj tx*.up_proj" "tx_down_proj tx*.down_proj"; do
        for f in ${GPTQ_FORMATS:-mxfp4 fp8_e4m3}; do
            set -- $l
            [ -d "$GPTQ_DIR/${f}__$1" ] || die "missing GPTQ model $GPTQ_DIR/${f}__$1"
            g=row; case $f in mx*) g=block32 ;; esac
            echo "${f}_gptq__$1_wa $f $g a $2 model=$GPTQ_DIR/${f}__$1"
        done
    done
}

# QuaRot: RTN weights and activations as rtn, after rotating both by the matrices in $QUAROT_DIR/<kind>.
# The slow tx3 runs come first so they spread over the GPUs.
runs_quarot() {
    [ -n "$QUAROT_DIR" ] || die "set QUAROT_DIR for mode quarot"
    echo "none none row wa *"
    for l in "tx3 tx*.qkv_proj,tx*.up_proj,tx*.down_proj" \
             "tx_qkv_proj tx*.qkv_proj" "tx_up_proj tx*.up_proj" "tx_down_proj tx*.down_proj"; do
        for f in ${QUAROT_FORMATS:-mxfp4}; do
            for r in ${QUAROT_ROTS:-block32}; do
                set -- $l
                [ -s "$QUAROT_DIR/$r/R_512.f32" ] || die "missing rotation $QUAROT_DIR/$r"
                g=row; case $f in mx*) g=block32 ;; esac
                echo "${f}_rot${r}__$1_wa $f $g wa $2 rot=$QUAROT_DIR/$r"
            done
        done
    done
}

# fq_quarot.py models: one run per dir in PTQ_MODELS, with its fq.env settings (format and layers from there too)
runs_ptq() {
    [ -n "$PTQ_MODELS" ] || die "set PTQ_MODELS for mode ptq"
    echo "none none row wa *"
    for d in $PTQ_MODELS; do
        [ -s $d/fq.env ] || die "missing $d/fq.env"
        f=$(sed -n 's/^FQ_FORMAT=//p' $d/fq.env); l=$(sed -n 's/^FQ_LAYERS=//p' $d/fq.env)
        g=row; case $f in mx*) g=block32 ;; esac
        echo "$(basename $d) $f $g a $l model=$d/model env=$d/fq.env"
    done
}

# GPU batch size sweep: per-tensor activation scales are taken over all chunks in the GPU batch, so they
# (and the output) depend on -C. fp16 and per-row fp8_e4m3 are controls; none_C512_rep measures run-to-run noise.
runs_batch() {
    for C in 64 128 256 512; do
        echo "none_C$C                            none      row    wa *             -C $C"
        echo "fp8_e4m3__tx_down_proj_a_C$C        fp8_e4m3  row    a  tx*.down_proj -C $C"
        echo "fp8_e4m3_tensor__tx_down_proj_a_C$C fp8_e4m3  tensor a  tx*.down_proj -C $C"
        echo "fp8_e4m3_tensor__tx_qkv_proj_a_C$C  fp8_e4m3  tensor a  tx*.qkv_proj  -C $C"
        echo "fp8_e5m2_tensor__tx_qkv_proj_a_C$C  fp8_e5m2  tensor a  tx*.qkv_proj  -C $C"
    done
    echo "none_C512_rep                         none      row    wa *             -C 512"
}

set -f  # FQ_LAYERS globs are for slorado, not the shell
case $MODE in
    all)   RUNS=$(runs_all) ;;
    layer) RUNS=$(runs_layer) ;;
    batch) RUNS=$(runs_batch) ;;
    w8a8)  RUNS=$(runs_w8a8) ;;
    rtn)   RUNS=$(runs_rtn) ;;
    gptq)  RUNS=$(runs_gptq) ;;
    quarot) RUNS=$(runs_quarot) ;;
    ptq)   RUNS=$(runs_ptq) ;;
    wa)    RUNS=$(runs_wa); export FQ_GRAN_W=row ;;
    *)     die "mode must be all, layer, batch, wa, w8a8, rtn, gptq, quarot or ptq, got '$MODE'" ;;
esac

if [ -n "$FQ_SWEEP_ONLY" ]; then
    RUNS=$(echo "$RUNS" | grep -E "$FQ_SWEEP_ONLY") || die "no run matches FQ_SWEEP_ONLY='$FQ_SWEEP_ONLY'"
fi
echo "$(echo "$RUNS" | wc -l) runs in total; this is cuda:$GPU, doing every ${N_GPUS}th starting at run $GPU"
i=0
while read -r name format gran target layers opts; do
    [ $((i % N_GPUS)) -eq $GPU ] && run $name $format $gran $target "$layers" "$opts"
    i=$((i + 1))
done <<< "$RUNS"
echo "[cuda:$GPU] done"

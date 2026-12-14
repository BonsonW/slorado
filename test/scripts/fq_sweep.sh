#!/bin/bash
# Fake-quant sweep: basecall with each fake-quant setting, align with minimap2, and write the identity
# (matches / alignment block length) of every alignment, as scripts/calculate_basecalling_accuracy.sh does.
# Scales are fixed by the format (thirdparty/dorado/fake_quant.h): fp8 one per row, MX one per block of 32.
#
# usage: test/scripts/fq_sweep.sh <rtn|w8a8|ptq> <model> <reads.blow5> <ref.idx|fa> <outdir> [gpu] [n_gpus]
#   rtn    RTN weights and activations: fp8_e4m3, fp8_e5m2, mxfp8_e4m3, mxfp8_e5m2 and mxfp4, one layer type per
#          run (tx*.qkv_proj, tx*.up_proj or tx*.down_proj, in every transformer block) and then all three together
#   w8a8   the same for fp8_e4m3 and fp8_e5m2 only
#   ptq    output dirs of test/scripts/fq_quarot.py (rotation, optionally SmoothQuant / GPTQ): PTQ_MODELS="<dir> ...";
#          each run is named after its dir, runs <dir>/model with the slorado settings in <dir>/fq.env
#   gpu n_gpus  run every n_gpus-th run starting at run number gpu, on cuda:<gpu> (default: 0 1).
#               For 4 GPUs start four copies with gpu = 0, 1, 2, 3 and n_gpus = 4, same outdir.
#   FQ_SWEEP_ONLY=<grep -E pattern>  only the runs whose line ("<run name> <format> ...") matches, e.g.
#               '^mxfp4__tx3_wa ' (to place single runs by hand; with CUDA_VISIBLE_DEVICES for the device)
#
# Each run writes <outdir>/<run>/{reads.fastq,reads.paf,identity.tsv,info.tsv}; <outdir>/none is the fp16
# baseline. Runs with an identity.tsv are skipped, so rerunning the same command resumes.
# Run from the slorado directory. minimap2 is test/tools/bin/minimap2, installed by test/extensive.sh.

set -e

die() { echo "Error: $*" >&2; exit 1; }
[ $# -eq 5 ] || [ $# -eq 7 ] || die "usage: $0 <rtn|w8a8|ptq> <model> <reads.blow5> <ref.idx|fa> <outdir> [gpu] [n_gpus]"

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

# run <name> <format> <target> <layers> [options]: basecall, align and score one fake-quant setting.
# Options: model=<dir> replaces <model> for this run; env=<file> exports the FQ_* settings in that file (fq.env of an
# fq_quarot.py model) after the others; anything else is passed to slorado.
run() {
    local name=$1 format=$2 target=$3 layers=$4 opts= model=$MODEL envf= w
    for w in $5; do
        case $w in
            model=*) model=${w#model=} ;;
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
    export FQ_FORMAT=$format FQ_TARGET=$target FQ_LAYERS=$layers
    unset FQ_ROT FQ_ROT_W
    if [ -n "$envf" ]; then set -a; . $envf; set +a; fi
    $SLORADO basecaller -x cuda:$GPU $opts -o $dir/reads.fastq $model $READS \
        < /dev/null 2> $dir/slorado.log || die "slorado failed, see $dir/slorado.log"

    # 2. align
    $MINIMAP2 -cx map-ont --secondary=no -t $NTHREADS $REF $dir/reads.fastq \
        > $dir/reads.paf 2> $dir/minimap2.log || die "minimap2 failed, see $dir/minimap2.log"

    # 3. identity
    awk 'BEGIN { print "identity" } { print $10 / $11 }' $dir/reads.paf > $dir/identity.tsv.tmp

    # 4. run settings
    local n_reads=$(( $(wc -l < $dir/reads.fastq) / 4 ))
    printf "format\tlayers\ttarget\tn_reads\topts\tmodel\trot\n" > $dir/info.tsv
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $format "$layers" $target $n_reads "${opts:-none}" $model ${FQ_ROT:-none} >> $dir/info.tsv

    # identity.tsv is written last, so a run that was cut off is redone next time
    mv $dir/identity.tsv.tmp $dir/identity.tsv
}

# runs: one line per run, "<run name> <FQ_FORMAT> <FQ_TARGET> <FQ_LAYERS> [options]"
LAYER_SETS=("tx3 tx*.qkv_proj,tx*.up_proj,tx*.down_proj"
            "tx_qkv_proj tx*.qkv_proj" "tx_up_proj tx*.up_proj" "tx_down_proj tx*.down_proj")

# RTN, weights and activations. The slow tx3 runs (all three layer types) first, so they land on consecutive
# GPUs instead of all on one.
runs_rtn() {
    echo "none none wa *"
    for l in "${LAYER_SETS[@]}"; do
        set -- $l
        for f in fp8_e4m3 fp8_e5m2 mxfp8_e4m3 mxfp8_e5m2 mxfp4; do
            echo "${f}__$1_wa $f wa $2"
        done
    done
}

# RTN W8A8. Formats in the outer loop so fp8_e5m2 (the expected negative example) runs last.
runs_w8a8() {
    echo "none none wa *"
    for f in fp8_e4m3 fp8_e5m2; do
        for l in "${LAYER_SETS[@]}"; do
            set -- $l
            echo "${f}__$1_wa $f wa $2"
        done
    done
}

# fq_quarot.py models: one run per dir in PTQ_MODELS, with its fq.env settings (format and layers from there too)
runs_ptq() {
    [ -n "$PTQ_MODELS" ] || die "set PTQ_MODELS for mode ptq"
    echo "none none wa *"
    for d in $PTQ_MODELS; do
        [ -s $d/fq.env ] || die "missing $d/fq.env"
        f=$(sed -n 's/^FQ_FORMAT=//p' $d/fq.env); l=$(sed -n 's/^FQ_LAYERS=//p' $d/fq.env)
        echo "$(basename $d) $f a $l model=$d/model env=$d/fq.env"
    done
}

set -f  # FQ_LAYERS globs are for slorado, not the shell
case $MODE in
    rtn)  RUNS=$(runs_rtn) ;;
    w8a8) RUNS=$(runs_w8a8) ;;
    ptq)  RUNS=$(runs_ptq) ;;
    *)    die "mode must be rtn, w8a8 or ptq, got '$MODE'" ;;
esac

if [ -n "$FQ_SWEEP_ONLY" ]; then
    RUNS=$(echo "$RUNS" | grep -E "$FQ_SWEEP_ONLY") || die "no run matches FQ_SWEEP_ONLY='$FQ_SWEEP_ONLY'"
fi
echo "$(echo "$RUNS" | wc -l) runs in total; this is cuda:$GPU, doing every ${N_GPUS}th starting at run $GPU"
i=0
while read -r name format target layers opts; do
    [ $((i % N_GPUS)) -eq $GPU ] && run $name $format $target "$layers" "$opts"
    i=$((i + 1))
done <<< "$RUNS"
echo "[cuda:$GPU] done"

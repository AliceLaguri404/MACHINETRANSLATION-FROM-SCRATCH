import argparse
import sacrebleu
import sys

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--references', type=str, required=True, help='Reference file (one per line)')
    ap.add_argument('--hypotheses', type=str, required=True, help='Hypothesis file (one per line)')
    ap.add_argument('--tokenize', type=str, default='intl', help='BLEU tokenization (e.g., intl, 13a)')
    ap.add_argument('--smooth_method', type=str, default='exp', help='BLEU smoothing method')
    ap.add_argument('--use_effective_order', action='store_true', help='Use effective n-gram order')
    ap.add_argument('--lowercase', action='store_true', help='Lowercase before scoring')
    return ap.parse_args()

def read_all(path):
    with open(path, encoding='utf-8') as f:
        # keep empty lines; strip only trailing newline
        return [ln.rstrip('\n') for ln in f]

def main():
    args = parse_args()
    refs = read_all(args.references)
    hyps = read_all(args.hypotheses)

    if len(refs) == 0 or len(hyps) == 0:
        print("Empty hypotheses or references; nothing to score.", file=sys.stderr)
        sys.exit(1)
    if len(refs) != len(hyps):
        print(f"Line count mismatch: refs={len(refs)} hyps={len(hyps)}", file=sys.stderr)
        sys.exit(2)

    if args.lowercase:
        refs = [r.lower() for r in refs]
        hyps = [h.lower() for h in hyps]

    bleu = sacrebleu.corpus_bleu(
        hyps, [refs],
        smooth_method=args.smooth_method,
        use_effective_order=args.use_effective_order,
        tokenize=args.tokenize,
    )
    chrf = sacrebleu.corpus_chrf(hyps, [refs])

    print(f"BLEU: {bleu.score:.2f}")
    print(f"chrF++: {chrf.score:.2f}")

if __name__ == '__main__':
    main()

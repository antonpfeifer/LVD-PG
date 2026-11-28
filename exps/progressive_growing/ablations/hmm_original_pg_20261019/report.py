"""Read only completed results; verify numeric summaries with Decimal."""
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
import json
from pathlib import Path
from io_hmm import ROOT,SOURCE


def ppl(metric):
    with localcontext() as context:
        context.prec=60
        value=(-Decimal(str(metric['sum_conditional_loglikelihood']))/Decimal(metric['windows'])).exp()
        assert abs(value-Decimal(metric['decimal_conditional_ppl']))<Decimal('1e-40')
        return str(value.quantize(Decimal('.01'),rounding=ROUND_HALF_EVEN))


def main():
    final=json.loads((ROOT/'final.json').read_text())
    rows=['# Original PG on the HMM-derived PC','',
          '| Model | Test PPL |','|---|---:|']
    for h in (128,256):
        old=json.loads((SOURCE/'results'/f'lvd_h{h}_seed20261018/final.json').read_text())
        metric=old['primary_final_schedule']['test']
        # Old baseline stores its independent Decimal value at precision 50.
        with localcontext() as context:
            context.prec=60
            value=(-Decimal(str(metric['sum_conditional_loglikelihood']))/Decimal(metric['windows'])).exp()
            text=str(value.quantize(Decimal('.01'),rounding=ROUND_HALF_EVEN))
        rows.append(f'| Existing LVD HMM, {h} states/position | {text} |')
    rows.append(f'| Original PG, final 256 heads | {ppl(final["primary_final"]["test"])} |')
    best=final['secondary_validation_selected']
    rows.append(f'| Validation-selected path, {best["heads"]} heads, {best["phase"]} | {ppl(best["test"])} |')
    rows+=['',final['architecture'],final['comparison_limit'],'',
           'PPL = exp(-sum log p(x32 | x1:31) / N), all latent choices marginalized.',
           'Same WikiText-2 words, vocabulary and splits; one seed. No BERT at inference.',
           'Python Decimal, precision 60; final display rounded to two decimal places, nearest, ties to even.','']
    (ROOT/'REPORT.md').write_text('\n'.join(rows))
    print('\n'.join(rows),flush=True)


if __name__=='__main__':main()

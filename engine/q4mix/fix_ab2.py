p = 'qmma_ab2.py'; s = open(p, encoding='utf-8').read()
a = "    if ONLY and"
s = s.replace(a, "    if t.tensor_type.name not in ('Q8_0','Q3_K','Q4_K','Q5_K','Q6_K','IQ2_XS','IQ3_XXS','IQ4_NL','IQ3_S','IQ2_S','IQ4_XS'): continue\n" + a, 1)
open(p, 'w', encoding='utf-8').write(s); print('fixed')

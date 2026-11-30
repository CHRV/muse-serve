"""Fit the same T(c) = c*S + C*(t(c)+d) on stock's rungs; stock verify step from the stock layer bench."""
from model import O, STOCK, LOADS
TT = {1: (46*226.8+16*220.1)/1e6, 16: (46*574.6+16*738.3)/1e6, 32: (46*730.0+16*1146.4)/1e6}
def tt(c):
    if c in TT: return TT[c]
    return TT[1] + (c-1)/15*(TT[16]-TT[1])
acc = {1: 3.9, 4: 3.9, 16: 4.0, 32: 4.1}
rows = [(c, O/STOCK[c][0], O/acc[c], tt(c)) for c in LOADS]
sxx=sum(c*c for c,*_ in rows); sxy=sum(c*C for c,T,C,t in rows); syy=sum(C*C for c,T,C,t in rows)
bx=sum(c*(T-C*t) for c,T,C,t in rows); by=sum(C*(T-C*t) for c,T,C,t in rows); det=sxx*syy-sxy*sxy
S=(bx*syy-by*sxy)/det; d=(sxx*by-sxy*bx)/det*1e3
print(f"stock: S = {S:.2f} s serial prefill per conversation, cycle overhead {d:.1f} ms")
for c,T,C,t in rows:
    m=c*S+C*(t+d/1e3); print(f"  c{c}: T {T:6.1f} model {m:6.1f}  prefill share {c*S/m:5.1%}  decode {C*(t+d/1e3):5.1f} s")

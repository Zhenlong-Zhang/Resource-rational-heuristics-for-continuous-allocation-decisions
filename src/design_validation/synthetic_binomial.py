"""Exact binomial upper tail by integer term recurrence; synthetic use only."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb

@lru_cache(maxsize=8192,typed=True)
def tail(x,n,p):
 if type(x)!=int or type(n)!=int or not 0<=x<=n or not isinstance(p,F) or not 0<=p<=1:raise ValueError('binomial domain')
 if x==0:return F(1)
 a,b=p.numerator,p.denominator;q=b-a
 if a==0:return F(0)
 if q==0:return F(1)
 denominator=b**n
 if x<=n//2:
  term=q**n;acc=term
  for k in range(x-1):
   term,rem=divmod(term*(n-k)*a,(k+1)*q)
   if rem:raise ArithmeticError('nonexact binomial recurrence')
   acc+=term
  return F(denominator-acc,denominator)
 term=comb(n,x)*a**x*q**(n-x);acc=term
 for k in range(x,n):
  term,rem=divmod(term*(n-k)*a,(k+1)*q)
  if rem:raise ArithmeticError('nonexact binomial recurrence')
  acc+=term
 return F(acc,denominator)

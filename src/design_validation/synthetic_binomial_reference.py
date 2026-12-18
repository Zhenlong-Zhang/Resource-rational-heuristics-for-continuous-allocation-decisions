"""Exact binomial upper tail, using a reverse integer recurrence.

This implementation is independent of the producer's recurrence. It preserves
the source reference's exact support/type semantics and rational result.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb

@lru_cache(maxsize=4096,typed=True)
def upper_tail(x,n,p):
 if type(x) is not int or type(n) is not int or not 0<=x<=n:raise ValueError('invalid integer counts')
 p=Fraction(p)
 if not 0<=p<=1:raise ValueError('probability outside [0,1]')
 if x==0:return Fraction(1)
 if p==0:return Fraction(0)
 if p==1:return Fraction(1)
 a,b=p.numerator,p.denominator;failure=b-a
 # Sum whichever tail contains fewer support terms, always descending k.
 if x <= n-x+1:
  top=x-1;term=comb(n,top)*a**top*failure**(n-top);total=term
  for k in range(top,0,-1):
   term,remainder=divmod(term*k*failure,(n-k+1)*a)
   if remainder:raise ArithmeticError('nonintegral binomial recurrence')
   total+=term
  return Fraction(b**n-total,b**n)
 term=a**n;total=term
 for k in range(n,x,-1):
  term,remainder=divmod(term*k*failure,(n-k+1)*a)
  if remainder:raise ArithmeticError('nonintegral binomial recurrence')
  total+=term
 return Fraction(total,b**n)

@lru_cache(maxsize=4096,typed=True)
def lower_bracket(x,n,error,bits=42):
 if type(x) is not int or type(n) is not int or not 0<=x<=n:raise ValueError('invalid integer counts')
 error=Fraction(error)
 if n<=0 or not 0<error<1 or type(bits) is not int or bits<1:raise ValueError('invalid CP domain')
 if x==0:return Fraction(0),Fraction(0)
 lo,hi=Fraction(0),Fraction(1)
 for _ in range(bits):
  mid=(lo+hi)/2;value=upper_tail(x,n,mid)
  if value==error:return mid,mid
  if value<error:lo=mid
  else:hi=mid
 return lo,hi

@lru_cache(maxsize=4096,typed=True)
def upper_bracket(x,n,error,bits=42):
 if type(x) is not int or type(n) is not int or not 0<=x<=n:raise ValueError('invalid integer counts')
 error=Fraction(error)
 if n<=0 or not 0<error<1 or type(bits) is not int or bits<1:raise ValueError('invalid CP domain')
 lo,hi=lower_bracket(n-x,n,error,bits)
 return 1-hi,1-lo

"""
modules/fmt.py
--------------
Price formatting helper. Har price ke liye decimals uski value se tay hote hain:
    77174.5    -> 77174.50     (crypto / index / stocks: 2 decimals)
    150.1234   -> 150.12       (JPY pairs bhi 2)
    1.08543    -> 1.08543      (forex: 5 decimals)
    0.000123   -> 0.000123
"""


def decimals_for(ref) -> int:
    """Is price (ref) ke liye kitne decimals theek hain."""
    try:
        a = abs(float(ref))
    except (TypeError, ValueError):
        return 2
    if a != a or a == 0:
        return 2
    if a >= 10:
        return 2
    if a >= 1:
        return 5
    if a >= 0.01:
        return 6
    return 8


def px(x, sign: bool = False) -> str:
    """Price/level ko readable string mein badlo. sign=True par +/- sign bhi lagta hai."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:  # NaN
        return "nan"
    d = decimals_for(v)
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def fx(x, ref, extra: int = 1, sign: bool = False) -> str:
    """
    Chhoti values (MACD, ATR, SL distance) ko price (ref) ke decimals + `extra` ke saath chhapo,
    taaki ek line ke saare numbers same decimals mein dikhein.
        fx(13.19, 77512)   -> '13.190'          fx(0.000150, 1.0854) -> '0.000150'
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:
        return "nan"
    d = decimals_for(ref) + extra
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
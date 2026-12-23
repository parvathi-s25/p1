from django import template

register = template.Library()


@register.filter
def pct(value, digits=1):
    """0.8734 -> '87.3%'"""
    try:
        return f"{float(value) * 100:.{int(digits)}f}%"
    except (TypeError, ValueError):
        return "-"


@register.filter
def signed(value, digits=4):
    try:
        return f"{float(value):+.{int(digits)}f}"
    except (TypeError, ValueError):
        return "-"


@register.filter
def bar(value):
    """Probability (0-1) -> CSS width percentage, clamped."""
    try:
        return max(0.0, min(100.0, float(value) * 100))
    except (TypeError, ValueError):
        return 0

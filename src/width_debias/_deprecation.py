"""Deprecated names for the mean squared width, kept as aliases.

The package calls the square of a fitted width the mean squared width, written
``sigma2`` in names, and keeps "variance" for noise and for the variance of an
estimate. The former names (``fit_variance``, ``var_bias``, ``true_variance``
and the others listed in the changelog) still work: each gives the same result
as its replacement and raises a :class:`DeprecationWarning` that names it. One
helper per kind of name (function, keyword argument, attribute, method) keeps
every module warning the same way.
"""
from __future__ import annotations

import functools
import warnings


def _warn(old: str, new: str, stacklevel: int = 3) -> None:
    warnings.warn(f"{old} is deprecated; use {new}", DeprecationWarning,
                  stacklevel=stacklevel)


def renamed_kwargs(mapping: dict[str, str], *, former_wins: bool = False):
    """Decorator: accept each former keyword in ``mapping`` (former -> current),
    warn, and pass its value on under the current name.

    Passing both names is a TypeError, as for any duplicated argument, unless
    ``former_wins``: a dataclass constructor takes the former name's value,
    because ``dataclasses.replace(obj, <former>=value)`` passes the field's
    current value under the current name and the change under the former.
    """
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, new in mapping.items():
                if old in kwargs:
                    if new in kwargs and not former_wins:
                        raise TypeError(f"{func.__qualname__}() got both {old!r} and {new!r}")
                    _warn(f"the keyword {old!r}", repr(new))
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)
        return wrapper
    return decorate


def renamed_function(func, old_name: str, kwargs: dict[str, str] | None = None):
    """A module-level alias for ``func`` under its former name, which warns on
    each call and also accepts the former keywords in ``kwargs``."""
    target = renamed_kwargs(kwargs) if kwargs else (lambda f: f)
    current = target(func)

    @functools.wraps(func)
    def alias(*args, **kw):
        _warn(f"{old_name}()", f"{func.__name__}()")
        return current(*args, **kw)
    alias.__name__ = old_name
    alias.__qualname__ = old_name
    alias.__doc__ = f"Deprecated alias of :func:`{func.__name__}`."
    return alias


def renamed_method(old_name: str, new_name: str, kwargs: dict[str, str] | None = None):
    """A method under its former name that warns and calls the current method
    by name, so a subclass that overrides the current method is still used."""
    def alias(self, *args, **kw):
        _warn(f"{type(self).__name__}.{old_name}()", f"{new_name}()")
        method = getattr(self, new_name)
        if kwargs:
            method = renamed_kwargs(kwargs)(method)
        return method(*args, **kw)
    alias.__name__ = old_name
    alias.__doc__ = f"Deprecated alias of :meth:`{new_name}`."
    alias._deprecated_alias = True
    return alias


def renamed_attribute(old_name: str, new_name: str) -> property:
    """A read-only property under the former name that warns and returns the
    current attribute."""
    def getter(self):
        _warn(f"the attribute {old_name!r}", repr(new_name))
        return getattr(self, new_name)
    getter._deprecated_alias = True
    return property(getter, doc=f"Deprecated alias of ``{new_name}``.")


def with_renamed_fields(cls, mapping: dict[str, str]):
    """Give a dataclass its former field names: a read-only property for each,
    and the former keyword in its constructor. Returns ``cls``."""
    for old, new in mapping.items():
        setattr(cls, old, renamed_attribute(old, new))
    cls.__init__ = renamed_kwargs(mapping, former_wins=True)(cls.__init__)
    return cls


def _is_alias(member) -> bool:
    return getattr(getattr(member, "fget", member), "_deprecated_alias", False)


def _uses_former(obj, current: str, former: str) -> bool:
    """True when ``obj`` was written before the rename: it has the former name
    but not the current one (a stand-in object), or its class overrides the
    former name below the class that defines the current one (a subclass of a
    package class that overrides the old method or property)."""
    if not hasattr(obj, current):
        return hasattr(obj, former)
    for klass in type(obj).__mro__:
        members = vars(klass)
        if current in members:
            return False
        if former in members and not _is_alias(members[former]):
            return True
    return False


def renamed_value(obj, current: str, former: str):
    """``obj.<current>``, or ``obj.<former>`` with a warning when ``obj`` was
    written before the rename (see :func:`_uses_former`). The package reads an
    experiment's, a model's or a lookup's renamed members through this, so
    objects made for an earlier release keep working."""
    if _uses_former(obj, current, former):
        _warn(f"{former} on {type(obj).__name__}", current)
        return getattr(obj, former)
    return getattr(obj, current)


def call_fit_sigma2(model, x, y):
    """``model.fit_sigma2(x, y)``, or the model's own ``fit_variance`` where it
    was written before the rename."""
    return renamed_value(model, "fit_sigma2", "fit_variance")(x, y)


def nominal_sigma2_of(exp):
    """The experiment's nominal mean squared width per frame, or its
    ``true_variance`` where it was written before the rename."""
    return renamed_value(exp, "nominal_sigma2", "true_variance")

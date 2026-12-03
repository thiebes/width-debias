"""Deprecated names for the mean squared width, kept as aliases.

The package calls the width quantity a fit returns the mean squared width,
written ``sigma2`` in names, keeps "variance" for noise and for the variance of
an estimate, and says "nominal" for a simulation input. The former names
(``fit_variance``, ``var_bias``, ``true_variance``, ``true_msd`` and the others
listed in the changelog) still work, and are kept until at least 1.0.0: each
gives the same result as its replacement and raises a
:class:`DeprecationWarning` that names it.

Three kinds of code written for 0.6.0 are covered:

* calls that use a former name: an alias for each function, keyword argument,
  method, attribute and dataclass field (:func:`renamed_kwargs`,
  :func:`renamed_function`, :func:`renamed_method`, :func:`renamed_attribute`,
  :func:`with_renamed_fields`);
* subclasses of a package class that override a former name:
  :func:`bridge_former_names` binds the current name to the override when the
  subclass is created, so the package's own calls reach it;
* stand-in objects that have only a former name: the package reads an
  experiment, a model or its fit result through :func:`renamed_value`.

Every warning is attributed to the first frame outside the package
(:func:`warn_outside`), so it points at the user's line and shows under
Python's default filters.
"""
from __future__ import annotations

import functools
import os
import sys
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
# Frames that stand between the user's line and the package: the standard
# library's dataclasses (dataclasses.replace) and the constructors it generates.
_PASS_THROUGH = ("dataclasses.py",)


def _inside(filename: str) -> bool:
    if filename == "<string>":
        return True
    path = os.path.abspath(filename)
    return path.startswith(_PACKAGE_DIR) or os.path.basename(path) in _PASS_THROUGH


def warn_outside(message: str, category: type[Warning]) -> None:
    """``warnings.warn`` attributed to the first frame outside the package.

    A fixed stacklevel breaks as soon as a wrapper adds a frame, and a warning
    attributed to package code is hidden by the default filters (they show a
    DeprecationWarning only from ``__main__``)."""
    frame, level = sys._getframe(1), 2     # stacklevel 2 is this function's caller
    while frame is not None and _inside(frame.f_code.co_filename):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def _warn(old: str, new: str) -> None:
    warn_outside(f"{old} is deprecated; use {new}", DeprecationWarning)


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


def _is_alias(member) -> bool:
    return getattr(getattr(member, "fget", member), "_deprecated_alias", False)


def _is_bridge(member) -> bool:
    return getattr(getattr(member, "fget", member), "_former_bridge", False)


def _current_member(klass, name: str):
    """The class member that implements ``name``, skipping the bridges that
    :func:`bridge_former_names` installs, or None for an instance attribute.

    A former-name alias calls this rather than ``getattr(self, name)``: in a
    subclass that overrides the former name and calls ``super()`` on it,
    ``getattr`` would reach the bridge back to that override and recurse."""
    for k in klass.__mro__:
        member = k.__dict__.get(name)
        if member is not None and not _is_bridge(member):
            return member
    return None


def renamed_method(old_name: str, new_name: str, kwargs: dict[str, str] | None = None):
    """A method under its former name that warns and calls the current method:
    a subclass's own override of the current name if it has one, otherwise the
    package's implementation."""
    def alias(self, *args, **kw):
        _warn(f"{type(self).__name__}.{old_name}()", f"{new_name}()")
        method = _current_member(type(self), new_name).__get__(self, type(self))
        if kwargs:
            method = renamed_kwargs(kwargs)(method)
        return method(*args, **kw)
    alias.__name__ = old_name
    alias.__doc__ = f"Deprecated alias of :meth:`{new_name}`."
    alias._deprecated_alias = True
    return alias


def renamed_attribute(old_name: str, new_name: str) -> property:
    """A property under the former name that warns, and reads or sets the
    current attribute (setting fails where the instance is frozen, as it did
    under the former name)."""
    def getter(self):
        _warn(f"the attribute {old_name!r}", repr(new_name))
        member = _current_member(type(self), new_name)
        if isinstance(member, property):
            return member.fget(self)
        return getattr(self, new_name)

    def setter(self, value):
        _warn(f"the attribute {old_name!r}", repr(new_name))
        setattr(self, new_name, value)
    getter.__name__ = setter.__name__ = old_name
    getter._deprecated_alias = True
    return property(getter, setter, doc=f"Deprecated alias of ``{new_name}``.")


def with_renamed_fields(cls, mapping: dict[str, str]):
    """Give a dataclass its former field names: a property for each, the former
    keyword in its constructor, and the current names for an instance pickled
    under the former ones. Returns ``cls``."""
    for old, new in mapping.items():
        setattr(cls, old, renamed_attribute(old, new))
    cls.__init__ = renamed_kwargs(mapping, former_wins=True)(cls.__init__)
    rename_pickled_attributes(cls, mapping)
    return cls


def rename_pickled_attributes(cls, mapping: dict[str, str]) -> None:
    """Load an instance pickled under the former attribute names into the
    current ones (pickles made with 0.6.0 hold the former names)."""
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update({mapping.get(k, k): v for k, v in state.items()})
        else:                                        # pragma: no cover
            raise TypeError(f"cannot restore {type(self).__name__} from {type(state)}")
    if "__setstate__" not in cls.__dict__:
        cls.__setstate__ = __setstate__


def _bridge(member, kwargs: dict[str, str] | None):
    """The current name's member for a subclass that overrides the former one."""
    if isinstance(member, property):
        def getter(self):
            return member.fget(self)
        getter._former_bridge = True
        return property(getter, member.fset, doc=member.__doc__)
    if not callable(member):
        return None
    to_former = {new: old for old, new in (kwargs or {}).items()}

    def bridge(self, *args, **kw):
        kw = {to_former.get(k, k): v for k, v in kw.items()}
        return member(self, *args, **kw)
    bridge.__name__ = getattr(member, "__name__", "bridge")
    bridge._former_bridge = True
    return bridge


def bridge_former_names(cls, mapping: dict[str, str], kwargs: dict[str, str] | None = None):
    """Make ``cls``'s subclasses that override a former name (former -> current
    in ``mapping``) use that override under the current name as well.

    When such a subclass is created, the current name is bound to its override,
    with ``kwargs`` (former -> current keyword names) translated back, and one
    warning points at the class statement. Every call the package makes through
    the current name then reaches the override, as the former name did."""
    names = dict(getattr(cls, "_former_names", {}))
    names.update(mapping)
    translations = dict(getattr(cls, "_former_kwargs", {}))
    translations.update({former: kwargs for former in mapping} if kwargs else {})
    cls._former_names = names
    cls._former_kwargs = translations

    def __init_subclass__(sub, **kw):
        super(cls, sub).__init_subclass__(**kw)
        for former, current in sub._former_names.items():
            member = sub.__dict__.get(former)
            if member is None or _is_alias(member) or current in sub.__dict__:
                continue
            bridge = _bridge(member, sub._former_kwargs.get(former))
            if bridge is None:
                continue
            _warn(f"{former} on {sub.__name__}", current)
            setattr(sub, current, bridge)
    cls.__init_subclass__ = classmethod(__init_subclass__)
    return cls


def _uses_former(obj, current: str, former: str) -> bool:
    """True when ``obj`` was written before the rename: it has the former name
    but not the current one (a stand-in object), or its class overrides the
    former name below the class that defines the current one."""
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
    written before the rename (see :func:`_uses_former`): a stand-in object, or
    an instance of a class that does not go through :func:`bridge_former_names`."""
    if _uses_former(obj, current, former):
        _warn(f"{former} on {type(obj).__name__}", current)
        return getattr(obj, former)
    return getattr(obj, current)


class _FitResultView:
    """A fit result written before the rename, with ``.variance``, seen with
    ``.sigma2`` as well; every other attribute is the result's own."""

    def __init__(self, result):
        self._result = result
        self.sigma2 = result.variance

    def __getattr__(self, name):
        return getattr(self._result, name)


def call_fit_sigma2(model, x, y):
    """``model.fit_sigma2(x, y)``, or the model's own ``fit_variance`` where it
    was written before the rename; a result with only ``.variance`` is read
    as ``.sigma2`` too."""
    result = renamed_value(model, "fit_sigma2", "fit_variance")(x, y)
    if not hasattr(result, "sigma2") and hasattr(result, "variance"):
        _warn(f"a fit result with variance and no sigma2 ({type(result).__name__})", "sigma2")
        result = _FitResultView(result)
    return result


def nominal_sigma2_of(exp):
    """The experiment's nominal mean squared width per frame, or its
    ``true_variance`` where it was written before the rename."""
    return renamed_value(exp, "nominal_sigma2", "true_variance")

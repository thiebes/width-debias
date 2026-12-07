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

Removing the former names (at 1.0.0 or later) takes three steps, and
``grep "_deprecation import"`` finds every module involved:

1. Delete each module's block headed ``# Former names (deprecated)``, and the
   former names in ``cnr.py`` (the ``@renamed_kwargs`` decorator on
   ``series_cnr`` and the ``with_renamed_fields`` call for ``SeriesCNR``) and
   in ``fisher.py``'s stand-in experiment.
2. Replace every inline :func:`renamed_value`, :func:`nominal_sigma2_of` and
   :func:`call_fit_sigma2` call in the core code by the plain attribute or
   method it reads, and drop the archive and pickle mappings of the former
   field names only if old files need no longer load.
3. Delete this module.
"""
from __future__ import annotations

import functools
import sys
import threading
import warnings

_PACKAGE = __name__.partition(".")[0]
# The standard library's dataclasses stands between the user's line and the
# package in dataclasses.replace.
_PASS_THROUGH_MODULES = ("dataclasses",)


def _inside(frame) -> bool:
    """Whether ``frame`` runs package code, judged by its module, not its file.

    A file name misleads both ways: the constructor a dataclass generates runs
    from ``<string>``, as does user code under ``python -c`` or ``exec``, and a
    sibling directory such as ``width_debias_tools`` shares the package's path
    prefix. The generated constructor's globals are its defining module's."""
    module = frame.f_globals.get("__name__", "")
    return (module == _PACKAGE or module.startswith(_PACKAGE + ".")
            or module in _PASS_THROUGH_MODULES)


def warn_outside(message: str, category: type[Warning]) -> None:
    """``warnings.warn`` attributed to the first frame outside the package.

    A fixed stacklevel breaks as soon as a wrapper adds a frame, and a warning
    attributed to package code is hidden by the default filters (they show a
    DeprecationWarning only from ``__main__``)."""
    frame, level = sys._getframe(1), 2     # stacklevel 2 is this function's caller
    while frame is not None and _inside(frame):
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


def _current_member_from(classes, name: str):
    """The first member named ``name`` in ``classes`` that is not a bridge
    :func:`bridge_former_names` installed, or None for an instance attribute."""
    for k in classes:
        member = k.__dict__.get(name)
        if member is not None and not _is_bridge(member):
            return member
    return None


def _alias_target(klass, old_name: str, new_name: str, is_this_alias):
    """The member a former-name alias calls.

    The alias looks the current name up in the class dictionaries, skipping
    bridges, rather than calling ``getattr(self, name)``: in a subclass that
    overrides the former name and calls ``super()`` on it, ``getattr`` would
    reach the bridge back to that override and recurse. When a class below the
    alias's owner overrides the former name, that override reached the alias
    through ``super()``, so the lookup starts at the alias's own class; from
    the instance's class it would land on the override again (directly, or
    through a lower current-name override that itself calls ``super()``)."""
    mro = klass.__mro__
    owner = next((i for i, k in enumerate(mro) if is_this_alias(k.__dict__.get(old_name))), 0)
    overridden_below = any(old_name in k.__dict__ and not _is_alias(k.__dict__[old_name])
                           for k in mro[:owner])
    return _current_member_from(mro[owner:] if overridden_below else mro, new_name)


def renamed_method(old_name: str, new_name: str, kwargs: dict[str, str] | None = None):
    """A method under its former name that warns and calls the current method:
    a subclass's own override of the current name if it has one, otherwise the
    package's implementation."""
    def alias(self, *args, **kw):
        _warn(f"{type(self).__name__}.{old_name}()", f"{new_name}()")
        method = _alias_target(type(self), old_name, new_name,
                               lambda m: m is alias).__get__(self, type(self))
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
        member = _alias_target(type(self), old_name, new_name,
                               lambda m: getattr(m, "fget", None) is getter)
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
        # A subclass that adds __slots__ pickles (instance dict, slot values).
        dict_state, slot_state = state if isinstance(state, tuple) else (state, None)
        if dict_state:
            self.__dict__.update({mapping.get(k, k): v for k, v in dict_state.items()})
        for name, value in (slot_state or {}).items():
            object.__setattr__(self, name, value)
    if "__setstate__" not in cls.__dict__:
        cls.__setstate__ = __setstate__


# The overrides running on this thread: (instance id, class, current name) ->
# how many calls deep.
_RUNNING_OVERRIDES = threading.local()


def _running() -> dict:
    if not hasattr(_RUNNING_OVERRIDES, "depth"):
        _RUNNING_OVERRIDES.depth = {}
    return _RUNNING_OVERRIDES.depth


def _run_override(key, call):
    depth = _running()
    depth[key] = depth.get(key, 0) + 1
    try:
        return call()
    finally:
        depth[key] -= 1
        if not depth[key]:
            del depth[key]


def _inherited(bridge, name: str, instance):
    """``name`` on ``instance`` as the parents of the class holding ``bridge``
    give it, through a parent's own bridge where the parent overrides the
    former name too.

    The class is looked up on the instance's own MRO rather than remembered:
    ``@dataclass(slots=True)`` builds a new class and copies the members of
    the one :func:`bridge_former_names` saw."""
    for klass in type(instance).__mro__:
        if klass.__dict__.get(name) is bridge:
            return getattr(super(klass, instance), name)
    raise AttributeError(name)               # pragma: no cover


def _bridge(member, kwargs: dict[str, str] | None, current: str):
    """The pair (former, current) of members that :func:`bridge_former_names`
    installs on a subclass whose ``member`` overrides the former name, or None.

    The current name runs the override. An override written while migrating
    may call the current name on ``self`` (``def fit_variance(self, x, y):
    return self.fit_sigma2(x, y)``); while the override runs, by either name,
    the current name gives the parent classes' implementation, which is what
    the call meant before the bridge existed, instead of recursing. So the
    override is wrapped to record that it is running, and the former name's
    own recursion (an override calling itself) is unaffected.

    A static or class method, or a plain value, under the former name gets no
    bridge (None): a static or class method has no instance to guard, and a
    value cannot be wrapped. :func:`bridge_former_names` warns that such an
    override is not used under the current name.
    """
    def key(instance):
        # The override itself identifies the subclass, also in the copy that
        # @dataclass(slots=True) makes of it.
        return (id(instance), id(member), current)

    if isinstance(member, property):
        def former_getter(self):
            return _run_override(key(self), lambda: member.fget(self))

        def getter(self):
            if key(self) in _running():
                return _inherited(bridge, current, self)
            return former_getter(self)
        getter._former_bridge = True
        bridge = property(getter, member.fset, member.fdel, doc=member.__doc__)
        return property(former_getter, member.fset, member.fdel, doc=member.__doc__), bridge
    if isinstance(member, (staticmethod, classmethod)) or not callable(member):
        return None
    to_former = {new: old for old, new in (kwargs or {}).items()}

    @functools.wraps(member)
    def former(self, *args, **kw):
        return _run_override(key(self), lambda: member(self, *args, **kw))

    def bridge(self, *args, **kw):
        if key(self) in _running():
            return _inherited(bridge, current, self)(*args, **kw)
        return former(self, *args, **{to_former.get(k, k): v for k, v in kw.items()})
    bridge.__name__ = getattr(member, "__name__", "bridge")
    bridge._former_bridge = True
    return former, bridge


def bridge_former_names(cls, mapping: dict[str, str], kwargs: dict[str, str] | None = None):
    """Make ``cls``'s subclasses that override a former name (former -> current
    in ``mapping``) use that override under the current name as well.

    When such a subclass is created, the current name is bound to its override,
    with ``kwargs`` (former -> current keyword names) translated back, and one
    warning points at the class statement. Every call the package makes through
    the current name then reaches the override, as the former name did.

    An override that cannot be bridged (a static or class method, or a plain
    value such as ``var_factor = 2.0``) is not used by the package's own calls,
    so results can differ from 0.6.0; that warning is a UserWarning, shown by
    the default filters wherever the class is defined."""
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
            members = _bridge(member, sub._former_kwargs.get(former), current)
            if members is None:
                warn_outside(f"{former} on {sub.__name__} is deprecated and, as a static or "
                             f"class method or a plain value, is not used by the package's "
                             f"own calls; define {current} instead", UserWarning)
                continue
            _warn(f"{former} on {sub.__name__}", current)
            setattr(sub, former, members[0])
            setattr(sub, current, members[1])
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

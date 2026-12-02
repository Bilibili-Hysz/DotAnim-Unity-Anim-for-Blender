# SPDX-License-Identifier: GPL-3.0-or-later
"""Register Blender RNA, menus and listeners with reverse-order teardown."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

import bpy


@dataclass(frozen=True, slots=True)
class PropertyBinding:
    """An RNA property to construct and attach during registration."""

    owner: type
    attr_name: str
    prop_factory: Callable[[], object]


class Registration:
    """Manage the callbacks and RNA types installed by an adapter."""

    def __init__(
        self,
        classes: tuple[type, ...],
        property_bindings: tuple[PropertyBinding, ...],
        menus: tuple[tuple[type, Callable], ...],
        hooks: tuple[Callable[[ExitStack], None], ...],
    ) -> None:
        self.classes = classes
        self.property_bindings = property_bindings
        self.menus = menus
        self.hooks = hooks
        self._teardown: ExitStack | None = None

    @property
    def registered(self) -> bool:
        """Report whether registration completed successfully."""
        return self._teardown is not None

    def register(self) -> None:
        """Install Blender resources and roll back a partial registration."""
        if self.registered:
            return
        with ExitStack() as teardown:
            for cls in self.classes:
                bpy.utils.register_class(cls)
                teardown.callback(bpy.utils.unregister_class, cls)
            for binding in self.property_bindings:
                setattr(binding.owner, binding.attr_name, binding.prop_factory())
                teardown.callback(delattr, binding.owner, binding.attr_name)
            for menu, draw in self.menus:
                menu.append(draw)
                teardown.callback(menu.remove, draw)
            for hook in self.hooks:
                hook(teardown)
            self._teardown = teardown.pop_all()

    def unregister(self) -> None:
        """Release hooks, menus, properties, and classes in reverse order."""
        teardown, self._teardown = self._teardown, None
        if teardown is not None:
            teardown.close()

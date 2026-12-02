# SPDX-License-Identifier: GPL-3.0-or-later
"""Register Blender RNA, menus and listeners with reverse-order teardown."""

from collections.abc import Callable
from contextlib import ExitStack

import bpy

from . import i18n, rig_settings
from .namespace import RIG_PROPERTY


class Registration:
    """Manage the callbacks and RNA types installed by an adapter."""

    def __init__(
        self,
        classes: tuple[type, ...],
        menus: tuple[tuple[type, Callable], ...],
        install_lifecycle: Callable[[ExitStack], None],
    ) -> None:
        self.classes = classes
        self.menus = menus
        self.install_lifecycle = install_lifecycle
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
            pointer = bpy.props.PointerProperty(type=rig_settings.DOTANIM_PG_rig_settings)
            setattr(bpy.types.Object, RIG_PROPERTY, pointer)
            teardown.callback(delattr, bpy.types.Object, RIG_PROPERTY)
            for menu, draw in self.menus:
                menu.append(draw)
                teardown.callback(menu.remove, draw)
            teardown.callback(i18n.unregister_translations)
            i18n.register_translations()
            self.install_lifecycle(teardown)
            self._teardown = teardown.pop_all()

    def unregister(self) -> None:
        """Release listeners before removing menus, rig properties, and RNA classes."""
        teardown, self._teardown = self._teardown, None
        if teardown is not None:
            teardown.close()

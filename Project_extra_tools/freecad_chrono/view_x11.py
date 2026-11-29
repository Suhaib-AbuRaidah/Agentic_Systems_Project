"""Move Irrlicht's X11 window into Qt without leaving it managed as a top-level."""

from __future__ import annotations

import time
from ctypes import CDLL, POINTER, Structure, byref, c_int, c_long, c_uint, c_ulong, c_void_p
from typing import Any

from PySide6.QtGui import QWindow


class _IrrlichtX11Data(Structure):
    # Irrlicht 1.8 SExposedVideoData::OpenGLLinux, opaque in PyChrono.
    _fields_ = [("display", c_void_p), ("context", c_void_p), ("window", c_ulong)]


class _WindowAttributes(Structure):
    # Xlib XSetWindowAttributes. Only override_redirect is passed to the server.
    _fields_ = [
        ("background_pixmap", c_ulong),
        ("background_pixel", c_ulong),
        ("border_pixmap", c_ulong),
        ("border_pixel", c_ulong),
        ("bit_gravity", c_int),
        ("win_gravity", c_int),
        ("backing_store", c_int),
        ("backing_planes", c_ulong),
        ("backing_pixel", c_ulong),
        ("save_under", c_int),
        ("event_mask", c_long),
        ("do_not_propagate_mask", c_long),
        ("override_redirect", c_int),
        ("colormap", c_ulong),
        ("cursor", c_ulong),
    ]


def embed_irrlicht(driver: Any) -> QWindow | None:
    if not driver.getName().startswith("OpenGL"):
        return None
    data = driver.getExposedVideoData()
    if data is None:
        return None
    handle = _IrrlichtX11Data.from_address(int(data))
    display, xid = handle.display, handle.window
    if not display or not xid:
        return None

    x11 = CDLL("libX11.so.6")
    x11.XDefaultScreen.argtypes = [c_void_p]
    x11.XWithdrawWindow.argtypes = [c_void_p, c_ulong, c_int]
    x11.XChangeWindowAttributes.argtypes = [c_void_p, c_ulong, c_ulong, POINTER(_WindowAttributes)]
    x11.XQueryTree.argtypes = [
        c_void_p,
        c_ulong,
        POINTER(c_ulong),
        POINTER(c_ulong),
        POINTER(c_void_p),
        POINTER(c_uint),
    ]
    x11.XMapWindow.argtypes = [c_void_p, c_ulong]
    x11.XFree.argtypes = [c_void_p]
    x11.XFlush.argtypes = [c_void_p]

    # Irrlicht maps the window during Initialize(). Withdraw it before Qt takes ownership
    # of its geometry and prevent the window manager from framing it again.
    attributes = _WindowAttributes(override_redirect=1)
    override_redirect_mask = 1 << 9
    x11.XWithdrawWindow(display, xid, x11.XDefaultScreen(display))
    x11.XChangeWindowAttributes(display, xid, override_redirect_mask, byref(attributes))
    x11.XFlush(display)
    deadline = time.monotonic() + 0.75
    while time.monotonic() < deadline:
        root, parent, children, count = c_ulong(), c_ulong(), c_void_p(), c_uint()
        status = x11.XQueryTree(
            display, xid, byref(root), byref(parent), byref(children), byref(count)
        )
        if children:
            x11.XFree(children)
        if status and parent.value == root.value:
            if window := QWindow.fromWinId(xid):
                return window
            break
        time.sleep(0.01)

    attributes.override_redirect = 0
    x11.XChangeWindowAttributes(display, xid, override_redirect_mask, byref(attributes))
    x11.XMapWindow(display, xid)
    x11.XFlush(display)
    return None

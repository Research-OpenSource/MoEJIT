"""Straight-line call sites rewritten by NetJIT at adapter initialization."""


def forecast_marker(rows, row_bytes, peers, splits):
    raise RuntimeError("NetJIT did not install the EP volume rule")


def forecast_site(rows, row_bytes, peers, splits):
    return forecast_marker(rows, row_bytes, peers, splits)


def release_marker(before_collective, event):
    raise RuntimeError("NetJIT did not install the EP release rule")


def collective_site(before_collective, event, native, group, payload, recv, send):
    release_marker(before_collective, event)
    return native(group, payload, recv, send)

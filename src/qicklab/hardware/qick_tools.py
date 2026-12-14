"""
qick_tools.py

This file provides the tools needed to connect to and configure the QICK boards. It handles the background setups so the boards are ready for experiments.

Dependencies:
    - Pyro4, qick

Usage:
    Import the module and use the functions such as make_proxy as needed.

Theme of this file:
This file is reserved for lab instrumentation control code. If you want to do analysis, please go to src/qicklab/analysis. For plotting scripts, please go to src/qicklab/analysis/plotting.
"""

import Pyro4
from qick import QickConfig


def make_proxy(proxy_cfg: dict = None):
    """
    Create and return a Pyro4 proxy to a QICK server plus its `QickConfig`.

    The function configures Pyro4 serialization options, connects to a Pyro name
    server, looks up the target proxy by name, and wraps the remote config in
    a `QickConfig`.

    Parameters
    ----------
    proxy_cfg : dict, optional
        Configuration dictionary with required keys:
          - 'ns_host' : str
              Hostname/IP of the Pyro4 name server.
          - 'proxy_name' : str
              Registered name of the remote object to connect to.
        Optional keys:
          - 'ns_port' : int (default 8888)
          - 'serializer' : str (default 'pickle')
          - 'pickle_protocol' or 'pickle_protocol_version' : int (default 4)

    Returns
    -------
    tuple
        (soc, soccfg) where:
          - soc : Pyro4.core.Proxy
              The connected Pyro4 proxy to the remote QICK server.
          - soccfg : qick.QickConfig
              Wrapper around the remote system configuration.

    Raises
    ------
    KeyError
        If required keys are missing from `proxy_cfg`.
    ValueError
        If values such as 'ns_port' or pickle protocol cannot be coerced to int.
    """
    if proxy_cfg is None:
        proxy_cfg = {}

    required = ["ns_host", "proxy_name"]
    missing = [k for k in required if k not in proxy_cfg]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")

    Pyro4.config.SERIALIZER = proxy_cfg.get("serializer", "pickle")
    Pyro4.config.PICKLE_PROTOCOL_VERSION = int(
        proxy_cfg.get("pickle_protocol", proxy_cfg.get("pickle_protocol_version", 4))
    )

    ns_host = proxy_cfg["ns_host"]
    ns_port = int(proxy_cfg.get("ns_port", 8888))
    proxy_name = proxy_cfg["proxy_name"]

    ns = Pyro4.locateNS(host=ns_host, port=ns_port)
    soc = Pyro4.Proxy(ns.lookup(proxy_name))
    soccfg = QickConfig(soc.get_cfg())
    return soc, soccfg

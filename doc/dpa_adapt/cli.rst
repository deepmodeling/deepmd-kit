DPA-ADAPT command reference
===========================

``dpa-adapt`` and ``dpaad`` accept the same arguments. Specify the subcommand
before its options. Quote patterns such as ``'datasets/qm9/gap/test/*'`` to expand
system directories in sorted order.

.. argparse::
   :module: dpa_adapt.cli
   :func: get_parser
   :prog: dpa-adapt

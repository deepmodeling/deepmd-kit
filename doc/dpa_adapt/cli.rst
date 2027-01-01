DPA-ADAPT command reference
===========================

Specify the ``dpa-adapt`` subcommand
before its options. Quote patterns such as ``'datasets/qm9/gap/test/*'`` to expand
system directories in sorted order.

.. argparse::
   :module: dpa_adapt.cli.arguments
   :func: get_parser
   :prog: dpa-adapt

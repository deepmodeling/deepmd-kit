.. _cli:

Command reference
=================

Use ``dp --help`` to list commands and ``dp train --help`` to inspect one command.
The :doc:`training input reference <train/train-input>` describes the fields
read from an input file.

.. argparse::
   :module: deepmd.cli.main
   :func: main_parser
   :prog: dp
   :nodefault:

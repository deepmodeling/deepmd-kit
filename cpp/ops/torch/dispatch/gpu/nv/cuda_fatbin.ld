/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Keep host code, the GOT and CUDA registration records within 2 GiB of
   each other. The records address the device images via full-width pointers.
   Page alignment keeps the images in a separate read-only segment. */
SECTIONS
{
  .nv_fatbin ALIGN(CONSTANT (MAXPAGESIZE)) : { *(.nv_fatbin) }
}
INSERT AFTER .bss;

# SPDX-License-Identifier: LGPL-3.0-or-later

file(STRINGS VERSION release LIMIT_COUNT 1)
string(REGEX MATCH "^[0-9]+[.][0-9]+[.][0-9]+" version "${release}")

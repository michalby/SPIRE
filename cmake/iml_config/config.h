/* Minimal stand-in for the autotools-generated config.h of IML 1.0.5.
 * IML's common.h only includes the standard headers when these macros
 * are set; without them modern compilers (Apple clang, GCC >= 14) reject
 * the implicit declarations of malloc/free/fmod/labs/memset/exit. */
#ifndef IML_CMAKE_CONFIG_H
#define IML_CMAKE_CONFIG_H 1

#define STDC_HEADERS 1
#define HAVE_STDLIB_H 1
#define HAVE_MATH_H 1
#define HAVE_TIME_H 1
#define HAVE_MEMSET 1

#include <stdlib.h>
#include <string.h>
#include <math.h>

#endif

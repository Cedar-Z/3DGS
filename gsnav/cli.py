"""Public command line for the reproducible GSNav framework."""
import argparse
import importlib
import sys

MODULES=dict(check='check',collect='collect',train='pipeline',
             configure='configure',prepare='atlas')


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=MODULES)
    if not args or args[0] in ('-h','--help'):p.print_help();return 0
    parsed=p.parse_args(args[:1])
    return importlib.import_module(__package__+'.'+MODULES[parsed.command]).main(args[1:])


if __name__=='__main__':raise SystemExit(main())

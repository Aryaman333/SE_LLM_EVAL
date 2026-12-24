"""Current JSS workflow. Historical statistics are superseded and left untouched."""
from . import reanalyse, tables


def main():
    reanalyse.main()
    tables.main()
    print('Regenerated survey_items.csv, survey_summary.csv and the five LaTeX tables.')


if __name__ == '__main__':
    main()

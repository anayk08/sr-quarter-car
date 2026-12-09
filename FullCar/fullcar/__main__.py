"""Allows `python -m fullcar` to start the full-car app."""

import multiprocessing


if __name__ == "__main__":

    multiprocessing.freeze_support()

    from fullcar.gui.fullcar_app import main

    main()

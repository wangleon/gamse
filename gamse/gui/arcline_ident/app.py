import os
import re
import sys
import datetime

import numpy as np

def ident_wavelength(spec, figfilename, title, linelist, identfilename=None,
    fitfuncname='gaussian', window_size=13, xorder=3, yorder=3, maxiter=10,
    clipping=3, q_threshold=10, fit_filter=None, figsize=(2500, 1500), dpi=150,
    ):
    """Identify the wavelengths of emission lines in the spectrum of a
    hollow-cathode lamp.

    Args:
        spec (:class:`numpy.dtype`): 1-D spectra.
        figfilename (str): Name of the output wavelength figure to be saved.
        title (str): A string to display as the title of calib figure.
        linelist (str): Name of wavelength standard file.
        identfilename (str): Name of an ASCII formatted wavelength identification
            file.
        window_size (int): Size of the window in pixel to search for the
            lines.
        xorder (int): Degree of polynomial along X direction.
        yorder (int): Degree of polynomial along Y direction.
        maxiter (int): Maximim number of interation in polynomial fitting.
        clipping (float): Threshold of sigma-clipping.
        q_threshold (float): Minimum *Q*-factor of the spectral lines to be
            accepted in the wavelength fitting.
        fit_filter (function): Function checking if a pixel/oder combination is
            within the accepted range.

    Returns:
        dict: A dict containing:

            * **coeff** (:class:`numpy.ndarray`) – Coefficient array.
            * **npixel** (*int*) – Number of pixels along the main dispersion
              direction.
            * **k** (*int*) – Coefficient in the relationship `order =
              k*aperture + offset`.
            * **offset** (*int*) – Coefficient in the relationship `order =
              k*aperture + offset`.
            * **std** (*float*) – Standard deviation of wavelength fitting in Å.
            * **nuse** (*int*) – Number of lines used in the wavelength
              fitting.
            * **ntot** (*int*) – Number of lines found in the wavelength
              fitting.
            * **identlist** (*dict*) – Dict of identified lines.
            * **window_size** (*int*) – Length of window in searching the
              line centers.
            * **xorder** (*int*) – Order of polynomial along X axis in the
              wavelength fitting.
            * **yorder** (*int*) – Order of polynomial along Y axis in the
              wavelength fitting.
            * **maxiter** (*int*) – Maximum number of iteration in the
              wavelength fitting.
            * **clipping** (*float*) – Clipping value of the wavelength fitting.
            * **q_threshold** (*float*) – Minimum *Q*-factor of the spectral
              lines to be accepted in the wavelength fitting.

    Notes:
        If **identfilename** is given and exist, load the identified wavelengths
        from this ASCII file, and display them in the calibration window. If not
        exist, save the identified list into **identfilename** with ASCII
        format.

    See also:
        :func:`recalib`
    """

    # initialize fitting list
    if identfilename is not None and os.path.exists(identfilename):
        from ...echelle.wlcalib import load_ident
        identlist = load_ident(identfilename)
    else:
        identlist = {}

    # load the wavelengths
    if os.path.exists(linelist):
        from astropy.table import Table
        line_list = Table.read(linelist, format='ascii.fixed_width_two_line')
    else:
        from ...echelle.wlcalib import get_linelist
        line_list = get_linelist(linelist)


    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib as mpl

    # display an interactive figure
    # reset keyboard shortcuts
    mpl.rcParams['keymap.pan']        = ''   # reset 'p'
    mpl.rcParams['keymap.fullscreen'] = ''   # reset 'f'
    mpl.rcParams['keymap.back']       = ''   # reset 'c'

    # import tkinter
    if sys.version_info[0] < 3:
        import Tkinter as tk
        import ttk
    else:
        import tkinter as tk
        import tkinter.ttk as ttk

    # initialize tkinter window
    master = tk.Tk()
    master.resizable(width=False, height=False)

    screen_width  = master.winfo_screenwidth()
    screen_height = master.winfo_screenheight()

    fig_width, fig_height  = figsize
    if None in [fig_width, fig_height]:
        # detremine window size and position
        window_width = int(screen_width-200)
        window_height = int(screen_height-200)
    else:
        window_width = fig_width + 500
        window_height = fig_height + 34

    x = int((screen_width-window_width)/2.)
    y = int((screen_height-window_height)/2.)
    master.geometry('%dx%d+%d+%d'%(window_width, window_height, x, y))

    from .calib_window import CalibWindow
    # display window
    calibwindow = CalibWindow(master,
                              width       = window_width,
                              height      = window_height-34,
                              dpi         = dpi,
                              spec        = spec,
                              figfilename = figfilename,
                              title       = title,
                              identlist   = identlist,
                              linelist    = line_list,
                              fitfuncname = fitfuncname,
                              window_size = window_size,
                              xorder      = xorder,
                              yorder      = yorder,
                              maxiter     = maxiter,
                              clipping    = clipping,
                              q_threshold = q_threshold,
                              fit_filter  = fit_filter,
                              )

    master.mainloop()

    # collect params from calibwindow
    coeff  = calibwindow.param['coeff']
    onorm  = calibwindow.param['onorm']
    npixel = calibwindow.param['npixel']
    k      = calibwindow.param['k']
    offset = calibwindow.param['offset']

    from ...echelle.wlcalib import get_wavelength
    aper = spec['aperture'][0]
    order = k*aper + offset
    wl = get_wavelength(coeff, npixel, onorm, np.arange(npixel), order)
    # refresh the direction code
    if wl[0] < wl[-1]:
        sign = '+'
    else:
        sign = '-'
    new_direction = 'x' + {1:'r', -1:'b'}[k] + sign

    # organize results
    result = {
              'coeff':       coeff,
              'npixel':      npixel,
              'onorm':       onorm,
              'k':           k,
              'offset':      offset,
              'std':         calibwindow.param['std'],
              'nuse':        calibwindow.param['nuse'],
              'ntot':        calibwindow.param['ntot'],
              'identlist':   calibwindow.identlist,
              'fitfuncname': calibwindow.param['fitfuncname'],
              'window_size': calibwindow.param['window_size'],
              'xorder':      calibwindow.param['xorder'],
              'yorder':      calibwindow.param['yorder'],
              'maxiter':     calibwindow.param['maxiter'],
              'clipping':    calibwindow.param['clipping'],
              'q_threshold': calibwindow.param['q_threshold'],
              'direction':   new_direction,
            }


    return result


def main(filename, output, linelist='ThAr', xorder=3, yorder=3, clipping=3,
         maxiter=5, qthreshold=10,
         fitfunc='gaussian', resume=None, windowsize=15,
         size=2500, dpi=150):

    import astropy.io.fits as fits

    # open input file
    hdulst = fits.open(filename)
    head = hdulst[0].header
    spec = hdulst[1].data
    hdulst.close()

    # get output figname
    mobj = re.match('(\S*)\.fit[s]?', os.path.basename(filename))
    fname = mobj.group(1)
    figname = '{}.png'.format(fname)

    # pop up a calibration window and identify the wavelengths manually
    calib = ident_wavelength(spec,
                             figfilename   = figname,
                             title         = os.path.basename(filename),
                             linelist      = linelist,
                             identfilename = resume,
                             fitfuncname   = fitfunc,
                             window_size   = windowsize,
                             xorder        = xorder,
                             yorder        = yorder,
                             maxiter       = maxiter,
                             clipping      = clipping,
                             q_threshold   = qthreshold,
                             figsize       = (size, size*0.6),
                             dpi           = dpi,
                             )

    from ...echelle.wlcalib import save_ident, reference_self_wavelength

    # save ident list as ASCII file
    # get outfilename
    # split dir and basename of input filename
    dirname = os.path.dirname(filename)
    fname = os.path.basename(filename)
    # get timestamp
    now = datetime.datetime.now()
    suffix = datetime.datetime.strftime(now, '%y%m%d-%H%M%S')
    outfilename = os.path.join(dirname, 'ident.{}.{}.dat'.format(fname, suffix))
    # save ident list
    save_ident(calib['identlist'], outfilename)

    # reference the ThAr spectra
    spec, card_lst, identlist = reference_self_wavelength(spec, calib)


    # save result as FITS file
    prefix = 'HIERARCH REDUCTION WLCALIB '
    for key, value in card_lst:
        # clear previous WLCALIB cards, if any
        # make sure there is only one such key in the header
        head[prefix+key] = value

    hdu_lst = fits.HDUList([
                fits.PrimaryHDU(header=head),
                fits.BinTableHDU(spec),
                fits.BinTableHDU(identlist),
                ])

    # save in midproc path as a wlcalib reference file
    hdu_lst.writeto(output, overwrite=True)
    message = 'Wavelength calibrated spectra written to {}'.format(output)
    print(message)

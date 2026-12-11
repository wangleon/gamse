import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as tck

if sys.version_info[0] < 3:
    import Tkinter as tk
    import ttk
else:
    import tkinter as tk
    import tkinter.ttk as ttk

from ...echelle.wlcalib import (identlinetype, is_identified, find_local_peak,
                                auto_line_fitting_filter, guess_wavelength,
                                get_wavelength, fit_wavelength)

class CalibWindow(tk.Frame):
    """Frame of the wavelength calibration window.

    Args:
        master (:class:`tk.TK`): Tkinter root window.
        width (int): Width of window.
        height (int): Height of window.
        dpi (int): DPI of figure.
        spec (:class:`numpy.dtype`): Spectra data.
        figfilename (str): Filename of the output wavelength calibration
            figure.
        title (str): A string to display as the title of calib figure.
        identlist (dict): Identification line list.
        linelist (list): List of wavelength standards (wavelength, species).
        fitfuncanme (str): Name of fitting function of each line.
        window_size (int): Size of the window in pixel to search for line
            peaks.
        xorder (int): Degree of polynomial along X direction.
        yorder (int): Degree of polynomial along Y direction.
        maxiter (int): Maximim number of interation in polynomial fitting.
        clipping (float): Threshold of sigma-clipping.
        q_threshold (float): Minimum Q (S/N) of the spectral lines to be
            accepted in the wavelength fitting.
        fit_filter: Fitting filter.
    """
    def __init__(self, master, width, height, dpi, spec, figfilename, title,
                 identlist, linelist, fitfuncname, window_size, xorder, yorder,
                 maxiter, clipping, q_threshold, fit_filter,
                 ):
        """Constructor of :class:`CalibWindow`.
        """

        self.master    = master
        self.spec      = spec
        self.identlist = identlist
        self.linelist  = linelist

        tk.Frame.__init__(self, master, width=width, height=height)

        self.param = {
            'mode':         'ident',
            'aperture':     self.spec['aperture'].min(),
            'figfilename':  figfilename,
            'title':        title,
            'aperture_min': self.spec['aperture'].min(),
            'aperture_max': self.spec['aperture'].max(),
            'npixel':       self.spec[0]['wavelength'].size,
            # parameters of displaying
            'xlim':         {},
            'ylim':         {},
            # line fitting parameters
            'i1':           None,
            'i2':           None,
            'fitfuncname':  fitfuncname,
            'window_size':  window_size,
            # line fitting results
            'fitfunc':      None,
            'param':        None,
            'std':          None,
            'residuals':    None,
            'center':       None,
            'amplitude':    None,
            'fwhm':         None,
            'background':   None,
            # parameters of converting aperture and order
            'k':            None,
            'offset':       None,
            # wavelength fitting parameters
            'xorder':       xorder,
            'yorder':       yorder,
            'maxiter':      maxiter,
            'clipping':     clipping,
            'q_threshold':  q_threshold,
            # wavelength fitting results
            'std':          0,
            'coeff':        np.array([]),
            'onorm':        None,
            'nuse':         0,
            'ntot':         0,
            'direction':    '',
            'fit_filter':   fit_filter,
            }

        self.fitdata = {}

        for row in self.spec:
            aperture = row['aperture']
            self.param['xlim'][aperture] = (0, len(row['wavelength'])-1)
            self.param['ylim'][aperture] = (None, None)
            self.fitdata[aperture] = {}

        # determine widget size
        info_width    = 400  # 500
        info_height   = height # - 500
        canvas_width  = width - info_width
        canvas_height = height
        # generate plot frame and info frame

        from .plot_frame import PlotFrame
        self.plot_frame = PlotFrame(master    = self,
                                    width     = canvas_width,
                                    height    = canvas_height,
                                    dpi       = dpi,
                                    identlist = self.identlist,
                                    linelist  = self.linelist,
                                    )
        from .info_frame import InfoFrame
        self.info_frame = InfoFrame(master    = self,
                                    width     = info_width,
                                    height    = info_height,
                                    identlist = self.identlist,
                                    linelist  = self.linelist,
                                    )
        # pack plot frame and info frame
        self.plot_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.info_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0,10))

        self.pack()

        self.plot_aperture()

        self.plot_linefit(None)

        self.plot_frame.canvas.draw()

        if len(self.identlist)>0:
            self.recenter()


        self.update_fit_buttons()

    def fit(self):
        """Fit the wavelength and plot the solution in the figure.
        """

        coeff, onorm, std, k, offset, nuse, ntot = fit_wavelength(
                identlist   = self.identlist,
                npixel      = self.param['npixel'],
                xorder      = self.param['xorder'],
                yorder      = self.param['yorder'],
                maxiter     = self.param['maxiter'],
                clipping    = self.param['clipping'],
                fit_filter  = self.param['fit_filter'],
                )

        # update self.param by new fitting results
        self.param['coeff']  = coeff
        self.param['onorm']  = onorm
        self.param['std']    = std
        self.param['k']      = k
        self.param['offset'] = offset
        self.param['nuse']   = nuse
        self.param['ntot']   = ntot

        message = 'Wavelength fitted. std={:.6f}, Ntot={}, Nuse={}'.format(
                    std, ntot, nuse)
        print(message)

        self.plot_wavelength()

        # udpdate the order/aperture string
        aperture = self.param['aperture']
        order = k*aperture + offset
        text = 'Order {} (Aperture {})'.format(order, aperture)
        self.info_frame.order_label.config(text=text)

        self.update_fit_buttons()

    def recenter(self):
        """Relocate the peaks for all the identified lines.
        """
        for aperture, list1 in self.identlist.items():
            mask = (self.spec['aperture'] == aperture)
            specdata = self.spec[mask][0]
            flux = specdata['flux']
            for row in list1:
                pix = int(round(row['pixel']))
                window_size = self.param['window_size']
                fitfuncname = self.param['fitfuncname']
                result = find_local_peak(flux, pix, window_size, fitfuncname)
                center = result['center']
                result = find_local_peak(flux, center, window_size, fitfuncname)

                # update the line parameters with the new fitting results
                row['i1']         = result['i1']
                row['i2']         = result['i2']
                row['pixel']      = result['center']
                row['amplitude']  = result['amplitude']
                row['fwhm']       = result['fwhm']
                row['background'] = result['background']
                row['q']          = result['amplitude']/result['std']

        # replot
        self.plot_aperture()

        self.plot_linefit(None)

        self.plot_frame.canvas.draw()

    def clearall(self):
        """Clear all the identified lines."""

        self.identlist = {}

        self.param['k']      = None
        self.param['offset'] = None
        self.param['std']    = 0
        self.param['coeff']  = np.array([])
        self.param['nuse']   = 0
        self.param['ntot']   = 0

        info_frame = self.info_frame
        # update the status of 3 buttons
        info_frame.line_frame.clr_button.config(state=tk.DISABLED)
        info_frame.line_frame.add_button.config(state=tk.DISABLED)
        info_frame.line_frame.del_button.config(state=tk.DISABLED)

        # update buttons
        info_frame.recenter_button.config(state=tk.DISABLED)
        info_frame.clearall_button.config(state=tk.DISABLED)
        info_frame.switch_button.config(state=tk.DISABLED)
        info_frame.auto_button.config(state=tk.DISABLED)

        # replot
        self.plot_aperture()

        self.plot_linefit(None)

        self.plot_frame.canvas.draw()


    def auto_identify(self):
        """Identify all lines in the wavelength standard list automatically.
        """
        k           = self.param['k']
        offset      = self.param['offset']
        coeff       = self.param['coeff']
        npixel      = self.param['npixel']
        onorm       = self.param['onorm']
        window_size = self.param['window_size']
        fitfuncname = self.param['fitfuncname']

        n_insert = 0
        for aperture in sorted(self.spec['aperture']):
            mask = self.spec['aperture'] == aperture
            flux = self.spec[mask][0]['flux']

            # scan every order and find the upper and lower limit of wavelength
            order = k*aperture + offset

            # generated the wavelengths for every pixel in this order
            pix_lst = np.arange(npixel)
            wave_lst = get_wavelength(coeff, npixel, onorm, pix_lst,
                                      np.repeat(order, npixel))
            # get wavelength range of this order
            w1 = min(wave_lst[0], wave_lst[-1])
            w2 = max(wave_lst[0], wave_lst[-1])

            # now scan the linelist
            for row in self.linelist:
                wl      = row['wave_air']
                element = row['element']
                ion     = row['ion']
                source  = row['source']
                if wl < w1:
                    continue
                if wl > w2:
                    break

                # wavelength in the range of this order
                # check if this line has already been identified
                if is_identified(wl, self.identlist, aperture):
                    continue

                # if this line has not been identified. find the peak
                diff = np.abs(wave_lst - wl)
                i = diff.argmin()
                result = find_local_peak(flux, i, window_size, fitfuncname)
                if result is None:
                    continue
                center = result['center']
                result = find_local_peak(flux, center, window_size, fitfuncname)
                if result is None:
                    # fitting failed. probably because of too few points
                    continue

                keep = auto_line_fitting_filter(result)
                if not keep:
                    continue

                # unpack the fitted parameters
                i1          = result['i1']
                i2          = result['i2']
                amplitude   = result['amplitude']
                center      = result['center']
                std         = result['std']
                fwhm        = result['fwhm']
                background  = result['background']

                # q = A/std is a proxy of signal-to-noise ratio.
                q = amplitude/std
                if q < self.param['q_threshold']:
                    continue

                '''
                fig = plt.figure(figsize=(6,4),tight_layout=True)
                ax = fig.gca()
                ax.plot(np.arange(i1,i2), flux[i1:i2], 'ro')
                newx = np.arange(i1, i2, 0.1)
                ax.plot(newx, gaussian_bkg(param[0], param[1], param[2],
                            param[3], newx), 'b-')
                ax.axvline(x=param[1], color='k',ls='--')
                y1,y2 = ax.get_ylim()
                ax.text(0.9*i1+0.1*i2, 0.1*y1+0.9*y2, 'A=%.1f'%param[0])
                ax.text(0.9*i1+0.1*i2, 0.2*y1+0.8*y2, 'BKG=%.1f'%param[3])
                ax.text(0.9*i1+0.1*i2, 0.3*y1+0.7*y2, 'FWHM=%.1f'%param[2])
                ax.text(0.9*i1+0.1*i2, 0.4*y1+0.6*y2, 'q=%.1f'%q)
                ax.set_xlim(i1,i2)
                fig.savefig('tmp/%d-%d-%d.png'%(aperture, i1, i2))
                plt.close(fig)
                '''

                # initialize line table
                if aperture not in self.identlist:
                    self.identlist[aperture] = np.array([], dtype=identlinetype)

                item = np.array((aperture, order, element, ion, wl, source,
                                 i1, i2, center, amplitude, fwhm, background,
                                 q, True, 0.0, 'a'), dtype=identlinetype)

                message = ' '.join([
                    'Aper {:3d}'.format(aperture),
                    'Ord {:3d}'.format(order),
                    '{:2s}'.format(element) if element is not np.ma.masked else '--',
                    '{:3s}'.format(ion) if ion is not np.ma.masked else '---',
                    '{:10.4f}'.format(wl),
                    '{:4d}-{:4d}'.format(i1, i2),
                    '{:10.5f}'.format(center),
                    '{:8.4f}'.format(fwhm),
                    'q={:6.2f}'.format(q),
                    ])
                print(message)


                # find the insert position
                insert_pos = np.searchsorted(self.identlist[aperture]['pixel'],
                                             center)

                self.identlist[aperture] = np.insert(self.identlist[aperture],
                                                     insert_pos, item)

                n_insert += 1


        message = '{} new lines inserted'.format(n_insert)
        print(message)

        self.fit()

    def switch(self):
        """Response funtion of switching between "ident" and "fit" mode.
        """

        if self.param['mode']=='ident':
            # switch to fit mode
            self.param['mode']='fit'

            self.plot_wavelength()

            self.info_frame.switch_button.config(text='Identify')

        elif self.param['mode']=='fit':
            # switch to ident mode
            self.param['mode']='ident'

            self.plot_aperture()
            self.plot_frame.canvas.draw()

            self.info_frame.switch_button.config(text='Plot')
        else:
            pass

        # update order navigation and aperture label
        self.info_frame.update_nav_buttons()
        self.info_frame.update_aperture_label()

    def next_aperture(self):
        """Response function of pressing the next aperture."""
        if self.param['aperture'] < self.spec['aperture'].max():
            self.param['aperture'] += 1
            self.plot_aperture()
            self.plot_linefit(None)
            self.plot_frame.canvas.draw()

    def prev_aperture(self):
        """Response function of pressing the previous aperture."""
        if self.param['aperture'] > self.spec['aperture'].min():
            self.param['aperture'] -= 1
            self.plot_aperture()
            self.plot_linefit(None)
            self.plot_frame.canvas.draw()

    def plot_linefit(self, info):

        # redraw spectra in ax2.
        # get the corresponding axes
        ax2 = self.plot_frame.ax2
        ax3 = self.plot_frame.ax3

        ax2.cla()
        ax3.cla()

        # if nothing to plot, return a None value
        if info is None:
            return None

        i1          = info['i1']
        i2          = info['i2']
        center      = info['center']
        fitfunc     = info['fitfunc']
        param       = info['param']
        std         = info['std']
        residuals   = info['residuals']

        # get flux
        aperture = self.param['aperture']
        mask = (self.spec['aperture'] == aperture)
        specdata = self.spec[mask][0]
        flux = specdata['flux']

        # plot fitting in ax3
        xdata = np.arange(i1, i2)
        ydata = flux[i1:i2]
        ax3.plot(xdata, ydata, 'o', color='C3')
        ax3.axvline(center, ls='--', color='k')
        # plot the fitted curve
        newx = np.linspace(xdata[0], xdata[-1], 100)
        ax3.plot(newx, fitfunc(param, newx), '-', color='C0', lw=1)
        ax3.set_xlim(xdata[0], xdata[-1])
        ax3._text.set_text('')

        # plot residuals in ax2
        ax2.plot(xdata, residuals, 'o', color='C3')
        ax2.axhline(y=0, color='k', ls='--', zorder=-1)
        ax2.axhline(y=std, color='k', ls=':', zorder=-1)
        ax2.axhline(y=-std, color='k', ls=':', zorder=-1)
        ax2.set_xlim(xdata[0], xdata[-1])
        ax2.set_ylim(-4*std, 4*std)
        ax2._text.set_text('RMS={:7.3e}'.format(std))

    def plot_aperture(self):
        """Plot a specific aperture in the figure.
        """
        aperture = self.param['aperture']
        mask = (self.spec['aperture'] == aperture)
        specdata = self.spec[mask][0]
        ydata = specdata['flux']
        npixel = len(ydata)
        xdata = np.arange(npixel)

        # redraw spectra in ax1
        ax1 = self.plot_frame.ax1
        fig = self.plot_frame.fig
        ax1.cla()
        ax1.plot(xdata, ydata, 'r-')
        x1, x2 = self.param['xlim'][aperture]
        y1, y2 = self.param['ylim'][aperture]
        if y1 is None:
            y1 = ax1.get_ylim()[0]
        if y2 is None:
            y2 = ax1.get_ylim()[1]

        #x1, x2 = xdata[0], xdata[-1]
        #y1, y2 = ax1.get_ylim()
        y1 = min(y1, 0)
        # plot identified line list
        # calculate ratio = value/pixel
        bbox = ax1.get_window_extent().transformed(
                fig.dpi_scale_trans.inverted())
        axwidth_pixel = bbox.width*fig.dpi
        pix_ratio = abs(x2-x1)/axwidth_pixel

        # plot identified lines with vertial dash lines
        if aperture in self.identlist and len(self.identlist[aperture])>0:
            self.ident_objects = []
            list1 = self.identlist[aperture]
            for item in list1:
                pixel      = item['pixel']
                wavelength = item['wavelength']

                # draw vertial dash line
                line = ax1.axvline(pixel, ls='--', color='k', lw=0.6)

                # draw text
                x = pixel+pix_ratio*10
                y = 0.4*y1+0.6*y2
                text = ax1.text(x, y, '{:.4f}'.format(wavelength), color='k',
                                rotation='vertical', fontstyle='italic',
                                fontsize=10)
                self.ident_objects.append((line, text))

        # plot the temporarily identified line
        #if self.param['center'] is not None:
        #    ax1.axvline(self.param['center'], linestyle='--', color='k', lw=0.6)

        #plot line list
        # get the (estimated) wavelength range of current displayed aperture
        w1, w2 = None, None

        # check global fitting results
        k       = self.param['k']
        offset  = self.param['offset']
        coeff   = self.param['coeff']
        onorm   = self.param['onorm']
        if len(coeff)>0 and k is not None and offset is not None:
            # get the order nomalization factros order1 and order2, which are
            #required by the get_wavelength() function
            pix_lst = np.arange(npixel)
            order = k*aperture + offset
            wave_lst = get_wavelength(coeff, npixel, onorm, pix_lst,
                                      np.repeat(order, npixel))
            diffwave_lst = np.diff(wave_lst)
            if (diffwave_lst>0).sum()==0 or (diffwave_lst<0).sum()==0:
                # all wavelength are monotonic
                # get wavelength range of this order
                w1 = min(wave_lst[0], wave_lst[-1])
                w2 = max(wave_lst[0], wave_lst[-1])
        elif aperture in self.identlist and len(self.identlist[aperture])>1:
            n = len(self.identlist[aperture])
            pix_lst = np.arange(npixel)
            x_lst = self.identlist[aperture]['pixel']
            wl_lst  = self.identlist[aperture]['wavelength']
            deg = min(self.param['xorder'], n-1)
            c = np.polyfit(x_lst, wl_lst, deg=deg)
            wave_lst = np.polyval(c, pix_lst)
            diffwave_lst = np.diff(wave_lst)
            if (diffwave_lst>0).sum()==0 or (diffwave_lst<0).sum()==0:
                # all wavelength are monotonic
                # get wavelength range of this order
                w1 = min(wave_lst[0], wave_lst[-1])
                w2 = max(wave_lst[0], wave_lst[-1])
        else:
            pass

        # wavelength range is known for this order
        if None not in [w1, w2]:
            m1 = self.linelist['wave_air'] > w1
            m2 = self.linelist['wave_air'] < w2
            m = m1 * m2
            for row in self.linelist[m]:
                dist = np.abs(wave_lst - row['wave_air'])
                pix = pix_lst[dist.argmin()]
                # plotted tick length is proportional to the line intensity
                if 'intlev' in self.linelist.colnames:
                    intlevel = row['intlev']
                    if intlevel is np.ma.masked:
                        intlevel = 4
                elif 'int' in self.linelist.colnames:
                    intensity = row['int']
                    if intensity is np.ma.masked:
                        intlevel = 4
                    elif intensity > 100:
                        intlevel = 1
                    elif intensity > 20:
                        intlevel = 2
                    elif intensity > 5:
                        intlevel = 3
                    else:
                        intlevel = 4
                else:
                    intlevel = 4

                ylen = (5 - intlevel)*0.02*(y2-y1)
                # use different colors and line width for identified lines
                if is_identified(row['wave_air'], self.identlist, aperture):
                    color = 'C3'
                    lw = 0.6
                else:
                    color = 'gray'
                    lw = 0.5
                # plot
                ax1.plot([pix, pix], [y2-ylen, y2], ls='-', color=color, lw=lw)

        # update the aperture number
        ax1._text.set_text('Aperture {}'.format(aperture))
        ax1.set_ylim(y1, y2)
        ax1.set_xlim(x1, x2)
        ax1.xaxis.set_major_locator(tck.MultipleLocator(500))
        ax1.xaxis.set_minor_locator(tck.MultipleLocator(100))
        ax1.set_xlabel('Pixel')
        ax1.set_ylabel('Flux')


        # update order navigation and aperture label
        self.info_frame.update_nav_buttons()
        self.info_frame.update_aperture_label()

    def plot_wavelength(self):
        """A wrap for plotting the wavelength solution."""

        aperture_lst = np.arange(self.param['aperture_min'],
                                 self.param['aperture_max']+1)

        kwargs = {
                'offset':   self.param['offset'],
                'onorm':    self.param['onorm'],
                'k':        self.param['k'],
                'coeff':    self.param['coeff'],
                'npixel':   self.param['npixel'],
                'std':      self.param['std'],
                'nuse':     self.param['nuse'],
                'ntot':     self.param['ntot'],
                'xorder':   self.param['xorder'],
                'yorder':   self.param['yorder'],
                'clipping': self.param['clipping'],
                'maxiter':  self.param['maxiter'],
                }

        if self.param['mode']=='fit':
            plot_ax1 = True
        else:
            plot_ax1 = False

        self.plot_frame.fig.plot_solution(self.identlist, aperture_lst,
                                            plot_ax1, **kwargs)

        self.plot_frame.canvas.draw()
        self.plot_frame.fig.patch.set_facecolor('#ffffff')
        self.plot_frame.fig.savefig(self.param['figfilename'])
        self.plot_frame.fig.patch.set_facecolor('#d9d9d9')
        message = 'Wavelength solution plotted in {}'.format(
                    self.param['figfilename'])
        print(message)

    def on_click(self, event):
        """Response function of clicking the axes.

        Double click means find the local peak and prepare to add a new
        identified line.
        """
        # double click on ax1: want to add a new identified line
        if event.inaxes == self.plot_frame.ax1 and event.dblclick:
            fig = self.plot_frame.fig
            ax1 = self.plot_frame.ax1
            line_frame = self.info_frame.line_frame
            aperture = self.param['aperture']
            if aperture in self.identlist:
                list1 = self.identlist[aperture]

            # get width of current ax in pixel
            x1, x2 = ax1.get_xlim()
            y1, y2 = ax1.get_ylim()
            iarray = fig.dpi_scale_trans.inverted()
            bbox = ax1.get_window_extent().transformed(iarray)
            width, height = bbox.width, bbox.height
            axwidth_pixel = width*fig.dpi
            # get physical Values Per screen Pixel (VPP) in x direction
            vpp = abs(x2-x1)/axwidth_pixel

            # check if peak has already been identified
            if aperture in self.identlist:

                dist = np.array([abs(line.get_xdata()[0] - event.xdata)/vpp
                                 for line, text in self.ident_objects])

                if dist.min() < 5:
                    # found. change the color of this line
                    imin = dist.argmin()
                    for i, (line, text) in enumerate(self.ident_objects):
                        if i == imin:
                            plt.setp(line, color='b')
                            plt.setp(text, color='b')
                        else:
                            plt.setp(line, color='k')
                            plt.setp(text, color='k')
                    wl = list1[imin]['wavelength']

                    # plot fitting of this line
                    for _wl, info in self.fitdata[aperture].items():
                        if abs(wl - _wl) < 1e-3:
                            self.plot_linefit(info)
                            break

                    # redraw the canvas
                    self.plot_frame.canvas.draw()

                    # select this line in the linetable
                    for i, record in enumerate(line_frame.item_lst):
                        item = record[0]
                        wave = record[1]
                        if abs(wl - wave)<1e-3:
                            break

                    line_frame.line_tree.selection_set(item)
                    pos = i/float(len(line_frame.item_lst))
                    line_frame.line_tree.yview_moveto(pos)

                    # put the wavelength in the search bar
                    line_frame.search_text.set(str(wl))

                    # update the status of 3 buttons
                    line_frame.clr_button.config(state=tk.NORMAL)
                    line_frame.add_button.config(state=tk.DISABLED)
                    line_frame.del_button.config(state=tk.NORMAL)

                    # end this function without more actions
                    return True
                else:
                    # not found. this is a new line.

                    # reset the colors of all other lines in this aperture
                    for line, text in self.ident_objects:
                        plt.setp(line, color='k')
                        plt.setp(text, color='k')

                    # clear the search bar
                    line_frame.search_text.set('')

                    # de-select the line table
                    sel_items = line_frame.line_tree.selection()
                    line_frame.line_tree.selection_remove(sel_items)

                    # update the status of 3 button
                    line_frame.clr_button.config(state=tk.DISABLED)
                    line_frame.add_button.config(state=tk.DISABLED)
                    line_frame.del_button.config(state=tk.DISABLED)

                    # continue to act

            # get the flux of current aperture
            mask = (self.spec['aperture'] == aperture)
            specdata = self.spec[mask][0]
            flux = specdata['flux']

            # find the peak of this line
            # first, find the local maximum around the clicking point
            # the searching window is set to be +-5 pixels
            i0 = int(event.xdata)
            i1 = max(int(round(i0 - 5*vpp)), 0)
            i2 = min(int(round(i0 + 5*vpp)), flux.size)
            local_max = i1 + flux[i1:i2].argmax()
            # now found the local max point
            window_size = self.param['window_size']
            fitfuncname = self.param['fitfuncname']

            result = find_local_peak(flux, local_max, window_size, fitfuncname)
            center = result['center']
            result = find_local_peak(flux, center, window_size, fitfuncname)

            # unpack the fitted parameters
            self.param['i1']            = result['i1']
            self.param['i2']            = result['i2']
            self.param['amplitude']     = result['amplitude']
            self.param['center']        = result['center']
            self.param['fwhm']          = result['fwhm']
            self.param['background']    = result['background']
            self.param['fitfunc']       = result['fitfunc']
            self.param['param']         = result['param']
            self.param['std']           = result['std']
            self.param['residuals']     = result['residuals']

            # plot fitting of this line
            self.plot_linefit(result)

            # temporarily plot this line
            #self.plot_aperture()
            # plot the temporarily identified line
            if self.param['center'] is not None:
                ax1.axvline(self.param['center'], ls='--', color='k', lw=0.6)

            # refresh canvas
            self.plot_frame.canvas.draw()

            line_frame.clr_button.config(state=tk.NORMAL)

            # guess the input wavelength
            guess_wl = guess_wavelength(center, aperture, self.identlist,
                                        self.linelist, self.param)

            if guess_wl is None:
                # wavelength guess failed
                #line_frame.search_entry.focus()
                # update buttons
                line_frame.add_button.config(state=tk.NORMAL)
                line_frame.del_button.config(state=tk.DISABLED)
            else:
                # wavelength guess succeed

                # check whether wavelength has already been identified
                if is_identified(guess_wl, self.identlist, aperture):
                    # has been identified, do nothing
                    # update buttons
                    line_frame.add_button.config(state=tk.DISABLED)
                    line_frame.del_button.config(state=tk.NORMAL)
                else:
                    # has not been identified yet
                    # put the wavelength in the search bar
                    line_frame.search_text.set(str(guess_wl))
                    # select this line in the linetable
                    for i, record in enumerate(line_frame.item_lst):
                        iid  = record[0]
                        wave = record[1]
                        if abs(guess_wl - wave)<1e-3:
                            break
                    line_frame.line_tree.selection_set(iid)
                    pos = i/float(len(line_frame.item_lst))
                    line_frame.line_tree.yview_moveto(pos)
                    # update buttons
                    line_frame.add_button.config(state=tk.NORMAL)
                    line_frame.del_button.config(state=tk.DISABLED)
                    # unset focus
                    self.focus()

    def on_add_ident(self):
        """Response function of identifying a new line.
        """
        aperture = self.param['aperture']
        k        = self.param['k']
        offset   = self.param['offset']

        line_frame = self.info_frame.line_frame

        if aperture not in self.identlist:
            self.identlist[aperture] = np.array([], dtype=identlinetype)

        list1 = self.identlist[aperture]

        i1         = self.param['i1']
        i2         = self.param['i2']
        pixel      = self.param['center']
        amplitude  = self.param['amplitude']
        fwhm       = self.param['fwhm']
        background = self.param['background']
        fitfunc    = self.param['fitfunc']
        param      = self.param['param']
        std        = self.param['std']
        residuals  = self.param['residuals']

        q = amplitude/std

        # get wavelength, element and ion from line table
        selected_iid_lst = line_frame.line_tree.selection()
        iid = selected_iid_lst[0]
        lineinfo = line_frame.line_tree.item(iid, 'values')
        wavelength = float(lineinfo[0])
        species = lineinfo[1]
        cols = species.split()
        element = cols[0]
        if len(cols)>1:
            ion = cols[1].strip()
        else:
            ion = ''
        source = lineinfo[2]
        line_frame.line_tree.selection_remove(selected_iid_lst)


        if k is None or offset is None:
            order = 0
        else:
            order = k*aperture + offset

        # add to identlist
        item = np.array((aperture, order, element, ion, wavelength, source,
                         i1, i2, pixel, amplitude, fwhm, background, q,
                         True, 0.0, 'm'), dtype=identlinetype)

        # find the insert position
        insert_pos = np.searchsorted(list1['pixel'], pixel)

        # insert into identified line list
        self.identlist[aperture] = np.insert(self.identlist[aperture],
                                             insert_pos, item)

        # insert into fitdata
        info = {'i1': i1, 'i2': i2, 'center': pixel, 'fitfunc': fitfunc,
                'param': param, 'std': std, 'residuals': residuals,
                }
        self.fitdata[aperture][wavelength] = info

        # reset line fitting parameters
        self.param['i1']         = None
        self.param['i2']         = None
        self.param['center']     = None
        self.param['fitfunc']    = None
        self.param['amplitude']  = None
        self.param['fwhm']       = None
        self.param['background'] = None
        self.param['param']      = None
        self.param['std']        = None
        self.param['residuals']  = None

        # reset the line table
        line_frame.search_text.set('')

        # update the status of 3 buttons
        line_frame.clr_button.config(state=tk.NORMAL)
        line_frame.add_button.config(state=tk.DISABLED)
        line_frame.del_button.config(state=tk.NORMAL)

        self.update_fit_buttons()

        # replot
        self.plot_aperture()

        self.plot_frame.canvas.draw()

    def on_delete_ident(self):
        """Response function of deleting an identified line.
        """
        line_frame = self.info_frame.line_frame
        target_wl = float(line_frame.search_text.get())
        aperture = self.param['aperture']
        list1 = self.identlist[aperture]

        wl_diff = np.abs(list1['wavelength'] - target_wl)
        mindiff = wl_diff.min()
        argmin  = wl_diff.argmin()
        if mindiff < 1e-3:
            # delete this line from ident list
            list1 = np.delete(list1, argmin)
            self.identlist[aperture] = list1

            # clear the search bar
            line_frame.search_text.set('')

            # de-select the line table
            sel_items = line_frame.line_tree.selection()
            line_frame.line_tree.selection_remove(sel_items)

            # update the status of 3 buttons
            line_frame.clr_button.config(state=tk.DISABLED)
            line_frame.add_button.config(state=tk.DISABLED)
            line_frame.del_button.config(state=tk.DISABLED)

            # update fit buttons
            self.update_fit_buttons()

            # replot
            self.plot_aperture()

            self.plot_linefit(None)

            self.plot_frame.canvas.draw()

    def on_draw(self, event):
        """Response function of drawing.
        """
        if self.param['mode'] == 'ident':
            ax1 = self.plot_frame.ax1
            aperture = self.param['aperture']
            self.param['xlim'][aperture] = ax1.get_xlim()
            self.param['ylim'][aperture] = ax1.get_ylim()

    def update_fit_buttons(self):
        """Update the status of fitting buttons.
        """
        nident = 0
        for aperture, list1 in self.identlist.items():
            nident += list1.size

        xorder = self.param['xorder']
        yorder = self.param['yorder']

        info_frame = self.info_frame

        if nident > (xorder+1)*(yorder+1) and len(self.identlist) > yorder+1:
            info_frame.fit_button.config(state=tk.NORMAL)
        else:
            info_frame.fit_button.config(state=tk.DISABLED)

        if len(self.param['coeff'])>0:
            info_frame.switch_button.config(state=tk.NORMAL)
            info_frame.auto_button.config(state=tk.NORMAL)
        else:
            info_frame.switch_button.config(state=tk.DISABLED)
            info_frame.auto_button.config(state=tk.DISABLED)

    def update_batch_buttons(self):
        """Update the status of batch buttons (recenter and clearall).
        """
        # count how many identified lines
        nident = 0
        for aperture, list1 in self.identlist.items():
            nident += list1.size

        info_frame = self.info_frame

        if nident > 0:
            info_frame.recenter_button.config(state=tk.NORMAL)
            info_frame.clearall_button.config(state=tk.NORMAL)
        else:
            info_frame.recenter_button.config(state=tk.DISABLED)
            info_frame.clearall_button.config(state=tk.DISABLED)

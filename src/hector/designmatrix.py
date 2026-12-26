# designmatrix.py
#
# Create design matrix
#
# This file is part of Hector 3.2.
#
# Hector is distributed under a source-available license.
# It may be used free of charge for academic, research, and other
# non-commercial purposes.
# Commercial use is not permitted under this license and requires a
# separate agreement with TeroMovigo - Earth Innovation Lda.
# The complete license terms are provided in the LICENSE file.
#
# 28/6/2026 Machiel Bos
#==============================================================================

import numpy as np
from mpmath import *
import sys
import os
from pathlib import Path
import math
from hector.control import Control
from hector.control import SingletonMeta
from hector.observations import Observations
from hector.my_calendar import compute_mjd
from hector._fpe import quiet_matmul

#--- Reference epoch of the periodic signals: 1 January 2000 (MJD), so that
#    the annual phase is the phase within the calendar year, as in Hector 2.2
MJD_PHASE0 = 51544.0

#==============================================================================
# Class definitions 
#==============================================================================
    
class DesignMatrix(metaclass=SingletonMeta):

    def __init__(self):
        """Define the class variables
        """
        #--- get Control parameters (singleton)
        control = Control()
        try:
            self.verbose = control.params['Verbose']
        except:
            self.verbose = True

        #--- Get observations (singleton)
        self.ts = Observations()

        #--- small number
        EPS = 1.0e-4
    
        self._read_periods(control)

        #--- For displaying in output, get Physical and Time unit
        try:
            self.phys_unit = control.params['PhysicalUnit']
        except:
            self.phys_unit = 'unkown'
        try:
            self.time_unit = control.params['TimeUnit']
        except:
            self.time_unit = 'unkown'

        #--- Degree Polynomial
        try:
            degree_polynomial = control.params["DegreePolynomial"]
        except:
            print("No Polynomial degree set, using offset + linear trend")
            degree_polynomial = 1;
        if (degree_polynomial<0 or degree_polynomial>12):
            print("Only polynomial degrees between 0 and 12 are allowed")
            sys.exit(1)
      
        self._read_component_counts(control)
        self._read_multivariate(control)

        self.n_degrees = degree_polynomial+1
        
        #--- Number of observations
        m = len(self.ts.data.index)
        if m==0:
            print('Zero length of time series!? am crashing...')
            sys.exit(1)
       
        #--- Reference epoch for the nominal bias (t=th column in H)
        try:
            reference_epoch = control.params["ReferenceEpoch"]
        except KeyError:
            reference_epoch = None
        if reference_epoch is None:
            #--- No ReferenceEpoch given: use middle of time-series
            self.th = 0.5*(self.ts.data.index[0] + self.ts.data.index[-1])
        else:
            if not isinstance(reference_epoch,list) or len(reference_epoch)!=3:
                print('Correct usage: ReferenceEpoch year month day')
                sys.exit(1)
            [year,month,day] = reference_epoch
            self.th = compute_mjd(year,month,day,0,0,0.0)
 
        self._build_H(EPS)


    def _read_periods(self,control):
        """ Read the periodic-signal periods (seasonal keywords plus
        the periodicsignals list) into self.periods / self.n_periods."""

        #--- Legacy stuff: 
        self.periods = []
        try:
            seasonal_signal  = control.params["seasonalsignal"]
            if seasonal_signal==True:
                self.periods.append(365.25)
        except:
            pass
        try:
            halfseasonal_signal  = control.params["halfseasonalsignal"]
            if halfseasonal_signal==True:
                self.periods.append(365.25/2.0)
        except:
            pass

        #--- How many periods and offsets do we habe?
        try:
            periodic_signals = control.params['periodicsignals']
        except:
            if self.verbose==True:
                print('No extra periodic signals are included.')
            periodic_signals = []

        if np.isscalar(periodic_signals)==True:
            self.periods.append(periodic_signals)
        else:
            for i in range(0,len(periodic_signals)):
                self.periods.append(periodic_signals[i])

        self.n_periods = len(self.periods)

    def _remove_redundant_offsets(self,EPS=1.0e-4):
        """ Drop offsets whose column in H would be all zeros, all ones
        (a copy of the intercept) or identical to another offset column,
        as Hector 2.2 did. Only valid (non-NaN) epochs count, so two
        offsets inside one data gap are redundant. Of each group of
        offsets between two consecutive observations the first one in the
        file is kept, as in 2.2: the columns agree on the observations but
        not on the gap rows, so this choice reproduces ln_det_HH and ln(L).
        Unlike 2.2, an offset at the first epoch (all ones) is dropped too.
        """

        if len(self.ts.offsets)==0:
            return
        isnan = self.ts.data['obs'].isna().to_numpy()
        t_valid = self.ts.data.index.to_numpy()[~isnan]
        m_valid = len(t_valid)

        #--- Same rule as _build_H: a step at t is active when offset<t+EPS
        n_active = [int(np.sum(t_valid+EPS>o)) for o in self.ts.offsets]

        keep = []
        first = {}  # n_active -> first offset in the file with it
        for j,o in enumerate(self.ts.offsets):
            n = n_active[j]
            if n==0 or n==m_valid:
                where = 'after the last' if n==0 else 'before the first'
                print('Removed offset at {0:10.4f}: {1:s} observation'.\
                                                        format(o,where))
            elif n in first:
                print('Removed offset at {0:10.4f}: no observations between'\
                      ' it and offset at {1:10.4f}'.format(o,first[n]))
            else:
                first[n] = o
                keep.append(o)

        self.ts.offsets = keep

    def _read_component_counts(self,control):
        """ Count the offset, post-seismic, slow-slip-event and
        multi-trend break columns requested by the control file."""

        try:
            estimate_offsets = control.params["estimateoffsets"]
        except:
            estimate_offsets = True
        if estimate_offsets==True:
            self._remove_redundant_offsets()
            self.n_offsets = len(self.ts.offsets)
        else:
            self.n_offsets = 0
        try:
            estimate_postseismic = control.params["estimatepostseismic"]
        except:
            estimate_postseismic = False   # as Hector 2.2
        if estimate_postseismic==True:
            self.n_postseismicexp = len(self.ts.postseismicexp)
            self.n_postseismiclog = len(self.ts.postseismiclog)
        else:
            self.n_postseismicexp = 0
            self.n_postseismiclog = 0
        try:
            estimate_sse = control.params["estimateslowslipevent"]
        except:
            estimate_sse = False   # as Hector 2.2
        if estimate_sse==True:
            self.n_ssetanh = len(self.ts.ssetanh)
        else:
            self.n_ssetanh = 0
        try:
            estimate_multitrend = control.params["estimatemultitrend"]
        except:
            estimate_multitrend = False
        if estimate_multitrend:
            self.n_breaks = len(self.ts.breaks)
        else:
            self.n_breaks = 0


    def _read_multivariate(self,control):
        """ Read the multivariate (geophysical-signal) channels from a
        mom or ncf file into self._geo_t / self._geo_signals."""

        self.n_channels = 0
        self.channel_names = []
        try:
            estimate_multivariate = control.params["estimatemultivariate"]
        except:
            estimate_multivariate = False

        if estimate_multivariate:
            try:
                fname_multivariate = control.params["MultiVariateFile"]
            except KeyError:
                print('estimatemultivariate requires MultiVariateFile keyword')
                sys.exit(1)

            try:
                mdir = Path(control.params["MultiVariateDir"])
            except KeyError:
                try:
                    mdir = Path(control.params["DataDirectory"])
                except KeyError:
                    mdir = Path(".")

            fpath = mdir / fname_multivariate

            if fpath.suffix.lower() in ('.ncf', '.nc'):
                #--- NCF path: read named channels from MultiVariateSignals
                #    (Control stores a single token as str, >1 tokens as list)
                try:
                    raw_signals = control.params["MultiVariateSignals"]
                    chan_names = raw_signals.split() if isinstance(raw_signals, str) \
                                 else list(raw_signals)
                except KeyError:
                    chan_names = []
                if not chan_names:
                    print('MultiVariateFile is ncf but MultiVariateSignals not set')
                    sys.exit(1)

                from hector.ncf import NCF
                t_sig, channels, _, _ = NCF().read(str(fpath))
                self._geo_t = np.array(t_sig)
                self._geo_signals = np.column_stack(
                    [np.array(channels[c], dtype=float) for c in chan_names]
                )
                self.n_channels = len(chan_names)
                self.channel_names = chan_names

            else:
                #--- Mom-file path: single signal from column 2
                t_sig, y_sig = [], []
                try:
                    with open(fpath) as fp:
                        for line in fp:
                            if line.startswith('#') or not line.strip():
                                continue
                            cols = line.split()
                            t_sig.append(float(cols[0]))
                            y_sig.append(float(cols[1]))
                except OSError:
                    print('Cannot open MultiVariateFile: {}'.format(fpath))
                    sys.exit(1)

                self._geo_t = np.array(t_sig)
                self._geo_signals = np.array(y_sig)[:, None]  # shape (n, 1)
                self.n_channels = 1
                self.channel_names = [fpath.stem]



    def _build_H(self,EPS):
        """ Assemble the design matrix H from the counted components:
        polynomial, periodic, offsets, post-seismic exp/log, sse-tanh,
        multi-trend ramps and interpolated geophysical signals."""

        m = len(self.ts.data.index)
        n = self.n_degrees + 2*self.n_periods + self.n_offsets + \
                self.n_postseismicexp + self.n_postseismiclog + self.n_ssetanh + \
                self.n_channels + self.n_breaks

        self.H = np.zeros((m,n))
        for i in range(0,m):

            #--- Polynomial
            self.H[i,0] = 1.0
            t = self.ts.data.index[i] - self.th
            for j in range(1,self.n_degrees):
                self.H[i,j] = self.H[i,j-1]*t

            #--- Periodic Signal (phase relative to 1 January 2000, as 2.2)
            if self.ts.ts_format=='gen':
                t = i*self.ts.sampling_period
            else:
                t = self.ts.data.index[i] - MJD_PHASE0
            for j in range(0,self.n_periods):
                self.H[i,self.n_degrees+2*j+0] = \
                   math.cos(2*math.pi*t/self.periods[j])
                self.H[i,self.n_degrees+2*j+1] = \
                   math.sin(2*math.pi*t/self.periods[j])

            #--- Offsets
            k = self.n_degrees+2*self.n_periods # use to remember index 
            for j in range(0,self.n_offsets):
                if self.ts.offsets[j]<self.ts.data.index[i]+EPS:
                    self.H[i,k+j] = 1.0

            #--- Post-seismic stuff exp
            k = k + self.n_offsets     # increase each time a bit
            t = self.ts.data.index[i]  # shorter notation
            for j in range(0,self.n_postseismicexp):
                [mjd,T] = self.ts.postseismicexp[j]
                if mjd<t+EPS:
                    self.H[i,k+j] = 1.0 - math.exp(-(t-mjd)/T)

            #--- Post-seismic stuff log
            k = k + self.n_postseismicexp  # add previous n_postseismicexp
            for j in range(0,self.n_postseismiclog):
                [mjd,T] = self.ts.postseismiclog[j]
                if mjd<t+EPS:
                    self.H[i,k+j] = math.log(1.0 + (t-mjd)/T)

            #--- Slow slip event, tanh
            k = k + self.n_postseismiclog  # add previous n_postseismiclog
            #    (at every epoch, as Hector 2.2: the tanh is smooth)
            for j in range(0,self.n_ssetanh):
                [mjd,T] = self.ts.ssetanh[j]
                self.H[i,k+j] = 0.5 * ( math.tanh((t-mjd)/T) - 1.0)

            #--- Multi-trend ramp columns: max(0, t_raw - t_break_j)
            if self.n_breaks > 0:
                k_break = self.n_degrees + 2*self.n_periods + self.n_offsets + \
                          self.n_postseismicexp + self.n_postseismiclog + \
                          self.n_ssetanh + self.n_channels
                t_raw = self.ts.data.index[i]
                for j in range(self.n_breaks):
                    if t_raw > self.ts.breaks[j] + EPS:
                        self.H[i, k_break + j] = t_raw - self.ts.breaks[j]

            #--- Geophysical signal columns filled after the loop via interp1d

        #--- Vectorised interpolation of geophysical signals onto observation epochs
        if self.n_channels > 0:
            from scipy.interpolate import interp1d
            t_obs = np.array(self.ts.data.index)
            if self._geo_t[0] > t_obs[0] + EPS:
                print('Geophysical signal starts too late: {:.4f} > {:.4f}'.format(
                    self._geo_t[0], t_obs[0]))
                sys.exit(1)
            if self._geo_t[-1] < t_obs[-1] - EPS:
                print('Geophysical signal ends too soon: {:.4f} < {:.4f}'.format(
                    self._geo_t[-1], t_obs[-1]))
                sys.exit(1)
            k_geo = self.n_degrees + 2*self.n_periods + self.n_offsets + \
                    self.n_postseismicexp + self.n_postseismiclog + self.n_ssetanh
            for j in range(self.n_channels):
                f = interp1d(self._geo_t, self._geo_signals[:, j], kind='linear')
                self.H[:, k_geo + j] = f(t_obs)


    def explain_singular(self):
        """ Reasons why H'H is not positive definite, for the error message.

        Two periods P1 and P2 drift apart by one cycle in 1/|1/P1 - 1/P2|
        (annual and draconitic: about 26 years); when the series covers only a
        small part of that cycle their sines and cosines are nearly the same
        columns.  A period longer than the series looks like the polynomial.
        The powers of t in days are not a cause: Cholesky is insensitive to
        the scaling of the columns (degree 12 over 20 years is still exact).

        Returns:
            list of strings, one per reason (never empty)
        """

        t = self.ts.data.index.to_numpy()
        if self.ts.ts_format=='gen':
            span = (len(t)-1)*self.ts.sampling_period
            fmt = lambda d: '{0:.4g} time units'.format(d)
        else:
            span = t[-1] - t[0]
            fmt = lambda d: '{0:.1f} years'.format(d/365.25)

        reasons = []
        periods = self.periods
        close = []   # (cycles of drift over the series, text), worst first
        for i in range(len(periods)):
            for j in range(i+1,len(periods)):
                df = abs(1.0/periods[i] - 1.0/periods[j])
                if df==0.0:
                    reasons.append('period {0:g} is included twice'.\
                                                    format(periods[i]))
                elif span*df<1.0:
                    close.append((span*df, 'periods {0:g} and {1:g} drift '\
                        'apart by only {2:.2g} cycles over the series (a '\
                        'full cycle takes {3:s})'.format(periods[i],\
                        periods[j],span*df,fmt(1.0/df))))
        close.sort()
        MAX_SHOWN = 8
        reasons += [text for _,text in close[:MAX_SHOWN]]
        if len(close)>MAX_SHOWN:
            reasons.append('and {0:d} more pairs of periods like these'.\
                                         format(len(close)-MAX_SHOWN))
        for p in periods:
            if p>span:
                reasons.append('period {0:g} is longer than the series'.\
                                                                format(p))

        if len(reasons)==0:
            reasons.append('check the offsets, the periodic signals, the '\
                'polynomial degree and the other terms of the model')
        reasons.insert(0,'the series spans {0:s}'.format(fmt(span)))
        return reasons



    def compute_amp(self,i,theta,error):
        """ Compute amplitude of periodic signal

        Args:
            i (int) : position in array (index)
            theta (array float): array of cos/sin values
            error (array float): array of associated std values

        Returns:
            amp (float) : estimated amplitude
            amp_err (float) : propagated error
        """

        sigma = 0.5*(error[i] + error[i+1])
        nu  = math.sqrt(pow(theta[i],2.0) + pow(theta[i+1],2.0))
        L12 = hyp1f1(-0.5, 1.0, -pow(nu/sigma,2.0)/2.0)
        amp = float(math.sqrt(math.pi/2.0)*sigma*L12)
        amp_err = float(math.sqrt(2.0*pow(sigma,2.0) + pow(nu,2.0) - \
                  math.pi*pow(sigma,2.0)/2.0*pow(L12,2.0)))

        return [amp,amp_err]



    def compute_pha(self,i,theta,error):
        """ Use Monte Carlo to estimate mean phase and std

        Args:
            i (int) : position in array (index)
            theta (array float): array of cos/sin values
            error (array float): array of associated std values

        Returns:
            amp (float) : estimated amplitude
            amp_err (float) : propagated error
        """

        #--- constant
        deg = 180.0/math.pi

        #--- As 2.2: each component with its own error and a fixed seed,
        #    so the printed phase is the same in every run
        n = 10000
        rng = np.random.default_rng(5489)

        x = theta[i+0] + error[i+0]*rng.standard_normal(n)
        y = theta[i+1] + error[i+1]*rng.standard_normal(n)
        v = np.arctan2(y,x)

        pha = v.mean()*deg
        pha_err = v.std(ddof=1)*deg

        return [pha,pha_err]



    def show_results(self,output,theta,error):
        """ Show results from least-squares on screen and save to json-dict

        Args:
            output (dictionary): where the estimate values are saved (json)
            theta (float array) : least-squares estimated parameters
            error (float array) : STD of estimated parameters
        """

        control = Control()
        if self.ts.ts_format in ('mom', 'ncf'):
            ds = 365.25
            display_time_unit = 'yr'
        else:
            ds = 1.0
            display_time_unit = self.time_unit

        if self.verbose==True:
            print("bias : {0:.3f} +/- {1:.3f} (at {2:.2f})".\
                                    format(theta[0],error[0],self.th))
							    
            if self.n_degrees>1:
                if abs(ds*theta[1])>0.01:
                    print("trend: {0:.3f} +/- {1:.3f} {2:s}/{3:s}".\
                             format(ds*theta[1],ds*error[1],self.phys_unit,display_time_unit))
                else:
                    print("trend: {0:e} +/- {1:e} {2:s}/{3:s}".\
                             format(ds*theta[1],ds*error[1],self.phys_unit,display_time_unit))
            if self.n_degrees>2:
                if abs(ds*ds*theta[1])>0.01:
                    print("quadratic (half acceleration):" + \
                        "{0:.3f} +/- {1:.3f} {2:s}/{3:s}^2".\
                            format(ds*ds*theta[2],ds*ds*error[2],self.phys_unit,display_time_unit))
                else:
                    print("quadratic (half acceleration):" + \
                        "{0:e} +/- {1:e} {2:s}/{3:s}^2".\
                            format(ds*ds*theta[2],ds*ds*error[2],self.phys_unit,display_time_unit))
            for j in range(3,self.n_degrees):
                if abs(pow(ds,j)*theta[1])>0.01:
                    print("degree {0:d}: {1:.3f} +/- {2:.3f} {3:s}/{4:s}^{0:d}".\
                        format(j,pow(ds,j)*theta[j],pow(ds,j)*error[j],self.phys_unit,display_time_unit))
                else:
                    print("degree {0:d}: {1:e} +/- {2:e} {3:s}/{4:s}^{0:d}".\
                        format(j,pow(ds,j)*theta[j],pow(ds,j)*error[j],self.phys_unit,display_time_unit))
            i = self.n_degrees
            for j in range(0,len(self.periods)):
                [amp,amp_err] = self.compute_amp(i,theta,error)
                [pha,pha_err] = self.compute_pha(i,theta,error)

                print("cos {0:8.3f} : {1:.3f} +/- {2:.3f} {3:s}".format(\
			                  self.periods[j],theta[i],error[i],self.phys_unit))
                i += 1
                print("sin {0:8.3f} : {1:.3f} +/- {2:.3f} {3:s}".format(\
			                  self.periods[j],theta[i],error[i],self.phys_unit))
                i += 1
                print("amp {0:8.3f} : {1:.3f} +/- {2:.3f} {3:s}".format(\
			                                 self.periods[j],amp,amp_err,self.phys_unit))
                print("pha {0:8.3f} : {1:.3f} +/- {2:.3f} degrees".format(\
			                                      self.periods[j],pha,pha_err))
            for j in range(0,self.n_offsets):
                print("offset at {0:10.4f} : {1:7.2f} +/- {2:5.2f} {3:s}".\
			                 format(self.ts.offsets[j],theta[i],error[i],self.phys_unit))
                i += 1
            for j in range(0,self.n_postseismicexp):
                [mjd,T] = self.ts.postseismicexp[j]
                print('exp relaxation at {0:10.4f} (T={1:8.2f}) : '.format(\
                        mjd,T) + '{0:7.2f} +/- {1:5.2f} {2:s}'.format(theta[i],\
                                                                error[i],self.phys_unit))
                i += 1
            for j in range(0,self.n_postseismiclog):
                [mjd,T] = self.ts.postseismiclog[j]
                print('log relaxation at {0:10.4f} (T={1:8.2f}) : '.format(\
                        mjd,T) + '{0:7.2f} +/- {1:5.2f} {2:s}'.format(theta[i],\
                                                                error[i],self.phys_unit))
                i += 1
            for j in range(0,self.n_ssetanh):
                [mjd,T] = self.ts.ssetanh[j]
                print('tanh sse at {0:10.4f} (T={1:8.2f}) : '.format(\
                        mjd,T) + '{0:7.2f} +/- {1:5.2f} {2:s}'.format(theta[i],\
                                                                error[i],self.phys_unit))
                i += 1
            for j in range(0,self.n_channels):
                print('scale factor of {0:s} : {1:9.4f} +/- {2:8.4f} {3:s}'.format(\
                                    self.channel_names[j],theta[i],error[i],self.phys_unit))
                i += 1
            if self.n_breaks > 0:
                seg_slope = ds * theta[1] if self.n_degrees > 1 else 0.0
                print('Piecewise trend segments:')
                print('  segment 1 (before {0:.1f}) : {1:7.3f} {2:s}/yr'.format(
                      self.ts.breaks[0], seg_slope, self.phys_unit))
                for j in range(self.n_breaks):
                    dslope = ds * theta[i]
                    dslope_err = ds * error[i]
                    seg_slope += dslope
                    end_lbl = ('{0:.1f}'.format(self.ts.breaks[j+1])
                               if j+1 < self.n_breaks else 'end')
                    print('  slope change at {0:.1f}  : {1:+7.3f} +/- {2:.3f} {3:s}/yr'.format(
                          self.ts.breaks[j], dslope, dslope_err, self.phys_unit))
                    print('  segment {0:d} ({1:.1f} - {2:s}) : {3:7.3f} {4:s}/yr'.format(
                          j+2, self.ts.breaks[j], end_lbl, seg_slope, self.phys_unit))
                    i += 1

        #--- JSON
        output['time_bias'] = self.th
        output['bias'] = theta[0]
        output['bias_sigma'] = error[0]
        if self.n_degrees>1:
            output['trend'] = ds*theta[1]
            output['trend_sigma'] = ds*error[1]
        if self.n_degrees>2:
            output['quadratic'] = ds*ds*theta[2]
            output['quadratic_sigma'] = ds*ds*error[2]
        for j in range(3,self.n_degrees):
            output['degree{0:3}'.format(j)] = pow(ds,j)*theta[j]
            output['degree{0:3}_sigma'.format(j)] = pow(ds,j)*error[j]

        i = self.n_degrees
        for j in range(0,len(self.periods)):
            [amp,amp_err] = self.compute_amp(i,theta,error)
            [pha,pha_err] = self.compute_pha(i,theta,error)
            output["amp_{0:.3f}".format(self.periods[j])]       = amp 
            output["amp_{0:.3f}_sigma".format(self.periods[j])] = amp_err
            output["pha_{0:.3f}".format(self.periods[j])]       = pha 
            output["pha_{0:.3f}_sigma".format(self.periods[j])] = pha_err

            output["cos_{0:.3f}".format(self.periods[j])] = theta[i] 
            output["cos_{0:.3f}_sigma".format(self.periods[j])] = error[i]
            i += 1 
            output["sin_{0:.3f}".format(self.periods[j])] = theta[i] 
            output["sin_{0:.3f}_sigma".format(self.periods[j])] = error[i]
            i += 1 
        output['jump_epochs'] = self.ts.offsets
        output['jump_sizes']  = theta[i:i+self.n_offsets].tolist()
        output['jump_sigmas'] = error[i:i+self.n_offsets].tolist()
        i += self.n_offsets
        if self.n_postseismicexp>0:
            output['postseismicexp_epochs'] = self.ts.postseismicexp
            output['postseismicexp_sizes']  = \
                                    theta[i:i+self.n_postseismicexp].tolist()
            output['postseismicexp_sigmas'] = \
                                    error[i:i+self.n_postseismicexp].tolist()
        i += self.n_postseismicexp
        if self.n_postseismiclog>0:
            output['postseismiclog_epochs'] = self.ts.postseismiclog
            output['postseismiclog_sizes']  = \
                                    theta[i:i+self.n_postseismiclog].tolist()
            output['postseismiclog_sigmas'] = \
                                    error[i:i+self.n_postseismiclog].tolist()
        i += self.n_postseismiclog
        if self.n_ssetanh>0:
            output['ssetanh_epochs'] = self.ts.ssetanh
            output['ssetanh_sizes']  = theta[i:i+self.n_ssetanh].tolist()
            output['ssetanh_sigmas'] = error[i:i+self.n_ssetanh].tolist()
        i += self.n_ssetanh
        if self.n_channels > 0:
            output['scale_factor_names']  = self.channel_names
            output['scale_factor_values'] = theta[i:i+self.n_channels].tolist()
            output['scale_factor_sigmas'] = error[i:i+self.n_channels].tolist()
        i += self.n_channels
        if self.n_breaks > 0:
            base = ds * theta[1] if self.n_degrees > 1 else 0.0
            seg_slopes = [base]
            for j in range(self.n_breaks):
                seg_slopes.append(seg_slopes[-1] + ds * theta[i + j])
            output['break_epochs']        = self.ts.breaks
            output['break_trend_changes'] = (ds * theta[i:i+self.n_breaks]).tolist()
            output['break_trend_sigmas']  = (ds * error[i:i+self.n_breaks]).tolist()
            output['trend_segments']      = seg_slopes
        output['PhysicalUnit'] = self.phys_unit


    @quiet_matmul
    def add_mod(self,theta):
        """ Compute xhat and add it to the Panda Dataframe

        Args:
            theta (array float): contains estimated least-squares parameters

        """

        xhat = self.H @ theta
        self.ts.add_mod(xhat)

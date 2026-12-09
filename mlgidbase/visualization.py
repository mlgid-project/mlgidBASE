import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm, is_color_like
from matplotlib.ticker import LogLocator
import logging
from pathlib import Path
from matplotlib.patches import Arc, Wedge
from itertools import cycle
import os
from .pygid_functions import read_conversion_from_nexus, read_detected_peaks, read_fitted_peaks, read_matched_data

def get_plot_params(font_size=14, axes_titlesize=14, axes_labelsize=18, grid=False, grid_color='gray',
                    grid_linestyle='--', grid_linewidth=0.5, xtick_labelsize=14, ytick_labelsize=14,
                    legend_fontsize=12, legend_loc='best', legend_frameon=True, legend_borderpad=1.0,
                    legend_borderaxespad=1.0, figure_titlesize=16, figsize=(6, 5), axes_linewidth=0.5,
                    savefig_dpi=600, savefig_transparent=False, savefig_bbox_inches=None,
                    savefig_pad_inches=0.1, line_linewidth=2, line_color='blue', line_linestyle='-',
                    line_marker=None, scatter_marker='o', scatter_edgecolors='black',
                    cmap='inferno'):
    """
    Sets the default settings for various parts of a Matplotlib plot, including font sizes, gridlines,
    legend, figure properties, and line styles. The function configures the default style for future
    plots created with Matplotlib.

    Parameters:
    - font_size (int): Default font size for text elements (e.g., title, labels, ticks).
    - axes_titlesize (int): Font size for axes titles.
    - axes_labelsize (int): Font size for axes labels (x and y).
    - grid (bool): Whether or not to display gridlines (True/False).
    - grid_color (str): Color of the gridlines (e.g., 'gray', 'black').
    - grid_linestyle (str): Line style of the gridlines (e.g., '--', '-', ':').
    - grid_linewidth (float): Width of the gridlines.
    - xtick_labelsize (int): Font size for x-axis tick labels.
    - ytick_labelsize (int): Font size for y-axis tick labels.
    - legend_fontsize (int): Font size for the legend text.
    - legend_loc (str): Location of the legend (e.g., 'best', 'upper right', 'lower left').
    - legend_frameon (bool): Whether to display a frame around the legend.
    - legend_borderpad (float): Padding between the legend's content and the legend's frame.
    - legend_borderaxespad (float): Padding between the legend and axes.
    - figure_titlesize (int): Font size for the figure title.
    - figsize (tuple): Size of the figure in inches (e.g., (6, 6)).
    - savefig_dpi (int): DPI for saving the figure (higher DPI means better quality).
    - savefig_transparent (bool): Whether the saved figure should have a transparent background.
    - savefig_bbox_inches (str): Defines what part of the plot to save (e.g., 'tight' to crop extra whitespace).
    - savefig_pad_inches (float): Padding added around the figure when saving.
    - line_linewidth (float): Line width for plot lines.
    - line_color (str): Color of the plot lines (e.g., 'blue', 'red').
    - line_linestyle (str): Line style (e.g., '-', '--', ':').
    - line_marker (str): Marker style for plot lines (e.g., 'o', 'x').
    - scatter_marker (str): Marker style for scatter plots (e.g., 'o', 'x').
    - scatter_edgecolors (str): Color for the edges of scatter plot markers (e.g., 'black').
    - cmap (str): Image colormap

    Returns a Matplotlib rc_context that can be used as a context manager
    to apply plot settings locally.
    """

    rc_params = {
        # Font
        'font.size': font_size,
        'axes.titlesize': axes_titlesize,
        'axes.labelsize': axes_labelsize,
        'xtick.labelsize': xtick_labelsize,
        'ytick.labelsize': ytick_labelsize,
        'legend.fontsize': legend_fontsize,
        'figure.titlesize': figure_titlesize,
        # Axes and grid
        'axes.grid': grid,
        'axes.linewidth': axes_linewidth,
        'grid.color': grid_color,
        'grid.linestyle': grid_linestyle,
        'grid.linewidth': grid_linewidth,
        'legend.loc': legend_loc,
        'legend.frameon': legend_frameon,
        'legend.borderpad': legend_borderpad,
        'legend.borderaxespad': legend_borderaxespad,
        # Figure
        'figure.figsize': figsize,
        'savefig.dpi': savefig_dpi,
        'savefig.transparent': savefig_transparent,
        'savefig.bbox': savefig_bbox_inches,
        'savefig.pad_inches': savefig_pad_inches,
        # Lines
        'lines.linewidth': line_linewidth,
        'lines.color': line_color,
        'lines.linestyle': line_linestyle,
        'lines.marker': line_marker if line_marker is not None else '',
        # Scatter
        'scatter.marker': scatter_marker,
        'scatter.edgecolors': scatter_edgecolors,
        # Colormap
        'image.cmap': cmap
    }
    return rc_params


def _plot_analysis_results(analysis,
                           detected_params,
                           fitted_params,
                           matched_params,
                           frame_num, entry,
                           return_result, plot_result,
                           clims, xlim, ylim,
                           save_fig, path_to_save_fig):
    """
    Dispatch plotting of analysis results from memory or file.

    Parameters
    ----------
    analysis : object
        Analysis object containing data and configuration.
    detected_params, fitted_params, matched_params : dict
        Visualization parameter dictionaries.
    frame_num : int or list or None
        Frame(s) to plot.
    entry : str or None
        NeXus entry name.
    return_result, plot_result : bool
        Control return and display behavior.
    clims, xlim, ylim : optional
        Plot scaling and axis limits.
    save_fig : bool
        Whether to save the figure.
    path_to_save_fig : str or None
        Output file path.
    """
    if not analysis.from_nexus:
        if not entry is None:
            analysis.logger.info(f"entry is ignored when analysis is from memory")
        entry = 'entry_0000'
        return _plot_analysis_results_from_memory(
            analysis,
            detected_params,
            fitted_params,
            matched_params,
            entry,
            frame_num,
            return_result, plot_result,
            clims, xlim, ylim,
            save_fig, path_to_save_fig
        )
    else:
        return _plot_analysis_results_from_file(
            analysis,
            detected_params,
            fitted_params,
            matched_params,
            entry, frame_num,
            return_result, plot_result,
            clims, xlim, ylim,
            save_fig, path_to_save_fig)

def plot_analysis_results(
                img, q_xy, q_z,
                detected_params,
                fitted_params,
                matched_params,
                return_result, plot_result,
                clims, xlim, ylim,
                save_fig, path_to_save_fig):
    """
    Plot GID analysis results in reciprocal space.

    Displays the intensity map together with optional overlays of detected peaks,
    fitted Gaussian components, and matched structural solutions.

    Parameters
    ----------
    img : ndarray
        2D reciprocal-space image (q-space intensity).
    q_xy : ndarray
        In-plane momentum transfer values (Å⁻¹).
    q_z : ndarray
        Out-of-plane momentum transfer values (Å⁻¹).
    detected_params : dict
        Parameters controlling visualization of detected peaks.
        Must include key ``'plot'`` (bool).
    fitted_params : dict
        Parameters controlling visualization of fitted peaks.
        Must include key ``'plot'`` (bool).
    matched_params : dict
        Parameters controlling visualization of matched solutions.
        Must include key ``'plot'`` (bool).
    return_result : bool
        If True, returns the matplotlib image object.
    plot_result : bool
        If True, displays the plot.
    clims : list or None
        Color limits [min, max] for intensity scaling.
    xlim : tuple or None
        Limits for q_xy axis.
    ylim : tuple or None
        Limits for q_z axis.
    save_fig : bool
        If True, saves the figure to disk.
    path_to_save_fig : str or None
        Path to save the figure.

    Returns
    -------
    matplotlib.image.AxesImage
        Image object corresponding to the plotted intensity map.
    """
    if clims is None:
        clims = get_clims(img, 5, 95)
        # clims = [np.nanmin(img[img > 0]), np.nanmax(img)]

    fig = plt.figure(constrained_layout=True)
    ax = plt.gca()

    p = ax.imshow(np.clip(img, clims[0], clims[1]),
                  norm=LogNorm(vmin=clims[0], vmax=clims[1]),
                  extent=[q_xy.min(), q_xy.max(), q_z.min(), q_z.max()],
                  aspect='equal',
                  origin='lower')

    ax.set_xlabel(r'$q_{xy}$ [$\mathrm{\AA}^{-1}$]')
    ax.set_ylabel(r'$q_{z}$ [$\mathrm{\AA}^{-1}$]')
    ax.tick_params(axis='both')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = fig.colorbar(p, cax=cax)
    cb.set_label('Intensity [arb. units]')
    cb.ax.yaxis.labelpad = 5

    cb.ax.yaxis.set_minor_locator(ticker.NullLocator())
    cb.locator = LogLocator(base=10.0, subs=[1.0], numticks=5)
    cb.update_ticks()

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if detected_params['plot']:
        _plot_detected(ax, detected_params)
    if fitted_params['plot']:
        _plot_fitted(ax, fitted_params)
    if matched_params['plot']:
        _plot_matched(ax, matched_params, fitted_params)

    if save_fig:
        if path_to_save_fig is not None:
            plt.savefig(path_to_save_fig, pad_inches=0.5, bbox_inches = 'tight')
            logging.info(f"Saved figure in {Path(path_to_save_fig).resolve()}")
        else:
            raise ValueError("path_to_save_fig is not defined.")
    if plot_result:
        plt.show()
    return fig, ax

def _plot_analysis_results_from_memory(analysis,
                                      detected_params,
                                      fitted_params,
                                      matched_params,
                                      entry,
                                      frame_num,
                                      return_result, plot_result,
                                      clims, xlim, ylim,
                                      save_fig, path_to_save_fig
                                      ):
    """
    Plot analysis results using in-memory data.

    Iterates over selected frames and overlays detection, fitting,
    and matching results stored in the analysis object.

    Parameters
    ----------
    analysis : object
        Analysis object with precomputed results.
    detected_params, fitted_params, matched_params : dict
        Visualization parameter dictionaries.
    entry : str
        Entry identifier (unused, kept for API consistency).
    frame_num : int, list, or None
        Frame selection.
    return_result, plot_result : bool
        Control return and display behavior.
    clims, xlim, ylim : optional
        Plot scaling and axis limits.
    save_fig : bool
        Whether to save the figure.
    path_to_save_fig : str or None
        Output file path.
    """
    # check_valid_data mutates these in place (e.g. sets ['plot'] = False for
    # a stage that wasn't run) and this function reads that back below - an
    # unconfigured plot type must arrive as {}, not None, since .get('plot')
    # on None raises AttributeError.
    detected_params = detected_params or {}
    fitted_params = fitted_params or {}
    matched_params = matched_params or {}
    analysis.check_valid_data(detected_params, fitted_params, matched_params)

    if isinstance(frame_num, int):
        frame_num = [frame_num]
    elif frame_num is None:
        frame_num = list(range(len(analysis.pygid_conversion.img_gid_q)))
    if not isinstance(frame_num, list):
        raise TypeError("frame_num should be a list / int / None.")
    fig_list_global = []
    for num in frame_num:
        fig_list = []
        if detected_params['plot']:
            img_container_detect = analysis.img_container_detect_list[num]
            detected_params['radius'] = img_container_detect.radius
            detected_params['radius_width'] = img_container_detect.radius_width
            detected_params['angle'] = img_container_detect.angle
            detected_params['angle_width'] = [abs(aw) for aw in img_container_detect.angle_width]
        if fitted_params['plot'] or matched_params['plot']:
            img_container_fit = analysis.img_container_fit_list[num]
            fitted_params['amplitude'] = img_container_fit.amplitude
            fitted_params['q_z'] = img_container_fit.qzqxyboxes[0]
            fitted_params['q_xy'] = img_container_fit.qzqxyboxes[1]
            fitted_params["radius"] = img_container_fit.radius
            fitted_params['is_ring'] = img_container_fit.is_ring
            fitted_params['id'] = img_container_fit.id
        if matched_params['plot']:
            container_matched = analysis.container_match_list[num]
            if container_matched is None:
                if matched_params['plot']:
                    analysis.logger.info(f"Found no matching solution for frame_num {num}")
                    matched_params_local = matched_params.copy()
                    matched_params_local['plot'] = False
                    fig, ax = _plot_single_frame(analysis,
                                       analysis.pygid_conversion.img_gid_q[num], analysis.q_xy, analysis.q_z,
                                           detected_params,
                                           fitted_params,
                                           matched_params_local,
                                           return_result, plot_result,
                                           clims, xlim, ylim,
                                           save_fig, path_to_save_fig)
                    fig_list.append((fig,ax))
                    continue
            matched_params['num'] = num
            for field_name, sol in zip(container_matched.field_names, container_matched.results_arrays):
                matched_params['solution'] = sol
                matched_params['field_name'] = field_name
                fig, ax = _plot_single_frame(analysis,
                                  analysis.pygid_conversion.img_gid_q[num], analysis.q_xy, analysis.q_z,
                                       detected_params,
                                       fitted_params,
                                       matched_params,
                                       return_result, plot_result,
                                       clims, xlim, ylim,
                                       save_fig, path_to_save_fig)
                fig_list.append((fig, ax))
        else:
            fig, ax = _plot_single_frame(analysis,
                              analysis.pygid_conversion.img_gid_q[num], analysis.q_xy, analysis.q_z,
                                   detected_params,
                                   fitted_params,
                                   matched_params,
                                   return_result, plot_result,
                                   clims, xlim, ylim,
                                   save_fig, path_to_save_fig)
            fig_list.append((fig, ax))
        fig_list_global.extend(fig_list)
    return fig_list_global



def _plot_analysis_results_from_file(analysis,
                                    detected_params,
                                    fitted_params,
                                    matched_params,
                                    entry,
                                    frame_num,
                                    return_result, plot_result,
                                    clims, xlim, ylim,
                                    save_fig, path_to_save_fig
                                    ):
    """
    Plot analysis results by reading data from a NeXus file.

    Parameters
    ----------
    analysis : object
        Analysis object with file-backed data.
    detected_params, fitted_params, matched_params : dict
        Visualization parameter dictionaries.
    entry : str or None
        Entry name to process.
    frame_num : int, list, or None
        Frame selection.
    return_result, plot_result : bool
        Control return and display behavior.
    clims, xlim, ylim : optional
        Plot scaling and axis limits.
    save_fig : bool
        Whether to save the figure.
    path_to_save_fig : str or None
        Output file path.
    """
    fig_list_global = []
    if entry is None:
        for entry in analysis.entry_dict:
            if analysis.entry_dict[entry]['img_type'] != 'img_gid_q':
                continue
            fig_list = _plot_analysis_results_single_entry(analysis,
                                                detected_params,
                                                     fitted_params,
                                                     matched_params,
                                                     entry,
                                                     frame_num,
                                                     return_result, plot_result,
                                                     clims, xlim, ylim,
                                                     save_fig, path_to_save_fig)
            fig_list_global.extend(fig_list)
        return fig_list_global
    if not entry in analysis.entry_dict:
        raise ValueError("entry not found in the NeXus file")
    return _plot_analysis_results_single_entry(analysis,
                                        detected_params,
                                             fitted_params,
                                             matched_params,
                                             entry,
                                             frame_num,
                                             return_result, plot_result,
                                             clims, xlim, ylim,
                                             save_fig, path_to_save_fig)


def _plot_analysis_results_single_entry(analysis,
                                        detected_params,
                                        fitted_params,
                                        matched_params,
                                        entry,
                                        frame_num,
                                        return_result, plot_result,
                                        clims, xlim, ylim,
                                        save_fig, path_to_save_fig
                                        ):
    """
    Plot all selected frames for a single NeXus entry.

    Parameters
    ----------
    analysis : object
        Analysis object with file-backed data.
    entry : str
        Entry name.
    frame_num : int, list, or None
        Frame selection.
    Other parameters
        Same as `_plot_analysis_results`.
    """
    frame_num_all = analysis.entry_dict[entry]['shape'][0]
    if isinstance(frame_num, int):
        frame_num = [frame_num]
    elif frame_num is None:
        frame_num = list(range(frame_num_all))
    if not isinstance(frame_num, list):
        raise TypeError("frame_num should be a list / int / None.")
    fig_list_entry = []
    for num in frame_num:
        fig_list = _plot_analysis_results_single_frame(
            analysis,
            detected_params,
            fitted_params,
            matched_params,
            entry,
            num,
            return_result, plot_result,
            clims, xlim, ylim,
            save_fig, path_to_save_fig
        )
        fig_list_entry.extend(fig_list)
    return fig_list_entry



def _plot_analysis_results_single_frame(analysis,
                                        detected_params,
                                        fitted_params,
                                        matched_params,
                                        entry,
                                        frame_num,
                                        return_result, plot_result,
                                        clims, xlim, ylim,
                                        save_fig, path_to_save_fig
                                        ):
    """
    Plot a single frame from a NeXus file.

    Loads conversion, detected peaks, fitted peaks, and optionally matched
    solutions, then visualizes them.

    Parameters
    ----------
    analysis : object
        Analysis object with file-backed data.
    entry : str
        Entry name.
    frame_num : int
        Frame index.
    Other parameters
        Same as `_plot_analysis_results`.
    """
    conversion = read_conversion_from_nexus(analysis.nexus, entry, frame_num)
    q_xy, q_z = conversion.matrix[0].q_xy, conversion.matrix[0].q_z
    name, fmt = os.path.splitext(path_to_save_fig)

    if detected_params['plot']:
        detected_peaks = read_detected_peaks(analysis.nexus, entry, frame_num)
        detected_params['radius'] = detected_peaks['radius']
        detected_params['radius_width'] = detected_peaks['radius_width']
        detected_params['angle'] = detected_peaks['angle']
        detected_params['angle_width'] = detected_peaks['angle_width']
    if fitted_params['plot'] or matched_params['plot']:
        fitted_peaks, _, _ = read_fitted_peaks(analysis.nexus, entry, frame_num)
        fitted_params['amplitude'] = fitted_peaks['amplitude']
        fitted_params['q_z'] = fitted_peaks['q_z']
        fitted_params['q_xy'] = fitted_peaks['q_xy']
        fitted_params["radius"] = fitted_peaks['radius']
        fitted_params['is_ring'] = fitted_peaks['is_ring']
        fitted_params['id'] = fitted_peaks['id']
    if matched_params.get('plot', False):
        container_matched = read_matched_data(analysis.filename, entry, frame_num)
        if len(container_matched) == 0:
            if matched_params.get('plot', False):
                analysis.logger.info(f"Found no matching solution for frame_num {frame_num}")
                matched_params_local = matched_params.copy()
                matched_params_local['plot'] = False
                path_to_save_fig_modif = f"{name}_{entry}_fr_{frame_num:04d}{fmt}"
                return [_plot_single_frame(analysis,
                                  conversion.img_gid_q[0], q_xy, q_z,
                                       detected_params,
                                       fitted_params,
                                       matched_params_local,
                                       return_result, plot_result,
                                       clims, xlim, ylim,
                                       save_fig, path_to_save_fig_modif)]
        matched_params['num'] = frame_num
        path_to_save_fig_modif = None
        fig_list = []
        for sol_ind in range(len(container_matched)):
            field_name, sol = container_matched[sol_ind]
            if field_name.startswith('matched_rings') and not matched_params.get('plot_rings', True):
                continue
            if field_name.startswith('matched_segments') and not matched_params.get('plot_segments', True):
                continue
            path_to_save_fig_modif = f"{name}_{entry}_fr_{frame_num:04d}_sol_{sol_ind:04d}{fmt}"
            matched_params['solution'] = sol
            matched_params['field_name'] = field_name
            fig, ax = _plot_single_frame(analysis,
                              conversion.img_gid_q[0], q_xy, q_z,
                                   detected_params,
                                   fitted_params,
                                   matched_params,
                                   return_result, plot_result,
                                   clims, xlim, ylim,
                                   save_fig, path_to_save_fig_modif)
            fig_list.append((fig, ax))
        return fig_list
        # if path_to_save_fig_modif is None:
        #     path_to_save_fig_modif = f"{name}_{entry}_fr_{frame_num:04d}{fmt}"
        #     matched_params = matched_params.copy()
        #     matched_params['plot'] = False
        #     return [_plot_single_frame(analysis,
        #                       conversion.img_gid_q[0], q_xy, q_z,
        #                            detected_params,
        #                            fitted_params,
        #                            matched_params,
        #                            return_result, plot_result,
        #                            clims, xlim, ylim,
        #                            save_fig, path_to_save_fig_modif)]
    else:
        path_to_save_fig_modif = f"{name}_{entry}_fr_{frame_num:04d}{fmt}"
        return [_plot_single_frame(analysis,
                          conversion.img_gid_q[0], q_xy, q_z,
                               detected_params,
                               fitted_params,
                               matched_params,
                               return_result, plot_result,
                               clims, xlim, ylim,
                               save_fig, path_to_save_fig_modif)]


def _plot_single_frame(analysis,
                      img, q_xy, q_z,
                      detected_params,
                      fitted_params,
                      matched_params,
                      return_result, plot_result,
                      clims, xlim, ylim,
                      save_fig, path_to_save_fig):
    """
    Plot a single frame with analysis overlays using analysis plotting settings.

    Parameters
    ----------
    analysis : object
        Analysis object containing plotting configuration.
    img : ndarray
        Image data in reciprocal space.
    q_xy, q_z : ndarray
        Reciprocal-space axes.
    detected_params, fitted_params, matched_params : dict
        Visualization parameter dictionaries.
    return_result, plot_result : bool
        Control return and display behavior.
    clims, xlim, ylim : optional
        Plot scaling and axis limits.
    save_fig : bool
        Whether to save the figure.
    path_to_save_fig : str
        Output file path.
    """
    with plt.rc_context(rc=analysis.plot_params):
        return plot_analysis_results(
            img, q_xy, q_z,
            detected_params,
            fitted_params,
            matched_params,
            return_result, plot_result,
            clims, xlim, ylim,
            save_fig, path_to_save_fig)



def _plot_detected(ax, detected_params):
    """
    Overlay detected peak regions on a plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    detected_params : dict
        Detection parameters including radius, width, and angles.
    """
    rad = detected_params['radius']
    radw = detected_params['radius_width']
    ang = detected_params['angle']
    angw = detected_params['angle_width']

    for i, (r, dr, a, da) in enumerate(zip(rad, radw, ang, angw)):
        # for sign in (-1, +1):
        #     ax.add_patch(Arc((0, 0), 2 * (r + sign * dr), 2 * (r + sign * dr),
        #                      theta1=a - da/2, theta2=a + da/2,
        #                      lw=detected_params.get('line_width', 0.5),
        #                      ls=detected_params.get('line_style', "--"),
        #                      color=detected_params.get('line_color', "black")))
        ax.add_patch(
            Wedge(
                (0, 0),
                r + dr,
                a - da / 2,
                a + da / 2,
                width=2 * dr,
                linewidth=detected_params.get('line_width', 0.01),
                linestyle=detected_params.get('line_style', '--'),
                edgecolor=detected_params.get('line_color', 'black'),
                facecolor='none',
            )
        )
        if detected_params.get('plot_id', False):
            x = r * np.cos(np.deg2rad(a))
            y = r * np.sin(np.deg2rad(a))

            ax.text(x, y, str(i),
                    ha='center', va='center',
                    fontsize=detected_params.get('text_size', 8),
                    color=detected_params.get('text_color', "black"),
                    clip_on=True,)

def _plot_fitted(ax, fitted_params):
    qxy, qz = np.array(fitted_params["q_xy"]), np.array(fitted_params["q_z"])
    amp, rad, rings = map(np.array, (
        fitted_params["amplitude"],
        fitted_params["radius"],
        fitted_params["is_ring"]
    ))

    # scatter non-rings
    mask = ~rings
    if fitted_params.get('plot_segments', True):
        _plot_fitted_peaks(ax, fitted_params, mask, amp, qxy, qz)

    if fitted_params.get('plot_rings', True):
        _plot_fitted_rings(ax, fitted_params, rings, amp, rad)

def _plot_fitted_peaks(ax, fitted_params, mask, amp, qxy, qz):
    if mask.any():
        color_spec = fitted_params.get('marker_edgecolor', 'bone')

        # --- case 1: colormap ---
        try:
            cmap = plt.get_cmap(color_spec)
            use_cmap = True
        except ValueError:
            use_cmap = False

        if use_cmap:
            norm = LogNorm(
                vmin=max(amp[mask].min(), 1e-3),
                vmax=amp[mask].max()
            )
            colors = cmap(norm(amp[mask]))
        else:
            # --- case 2: single color ---
            if not is_color_like(color_spec):
                raise ValueError(f"Invalid color or colormap: {color_spec}")
            colors = color_spec

        ax.scatter(
            qxy[mask],
            qz[mask],
            facecolors=fitted_params.get('marker_facecolor', 'none'),
            edgecolors=colors,
            marker=fitted_params.get('marker', 'o'),
            s=fitted_params.get('marker_size', 50),
            linewidths=fitted_params.get('line_width', 1),
        )

        # --- labels inside scatter ---
        if fitted_params.get('plot_id', False):
            idx_non_ring = np.where(mask)[0]
            for i, x, y in zip(idx_non_ring, qxy[mask], qz[mask]):
                ax.text(
                    x, y, str(i),
                    ha='center', va='center',
                    fontsize=fitted_params.get('text_size', 8),
                    color=fitted_params.get('text_color', "black"),
                    clip_on=True,
                )

def _place_ring_label(ax, r, ang_deg, idx, _params, tx = None):
    if tx is None:
        tx = _params.get('text_color', "black")
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    y_top = ylim[1]
    delta_deg = 5
    # --- try intersection with top boundary ---
    if r >= abs(y_top):
        x_candidate = np.sqrt(max(r**2 - y_top**2, 0))

        for x in (x_candidate, -x_candidate):
            if xlim[0] <= x <= xlim[1]:
                y = y_top

                angle = np.degrees(np.arctan2(y, x))

                # --- move along the ring ---
                new_angle = angle - delta_deg  # "down" along circle
                theta = np.radians(new_angle)

                x_new = r * np.cos(theta)
                y_new = r * np.sin(theta)

                rotation = new_angle - 90

                ax.text(x_new, y_new, str(idx),
                        ha='center', va='center',
                        fontsize=_params.get('text_size', 8),
                        color=tx,
                        rotation=rotation,
                        rotation_mode='anchor',
                        clip_on=True)
                return

    # --- fallback: regular arc placement ---
    ang_rad = np.deg2rad(ang_deg)
    x = r * np.cos(ang_rad)
    y = r * np.sin(ang_rad)
    rotation = ang_deg - 90

    ax.text(x, y, str(idx),
            ha='center', va='center',
            fontsize=_params.get('text_size', 8),
            color=tx,
            rotation=rotation,
            rotation_mode='anchor',
            clip_on=True,)


# def _plot_fitted_rings(ax, fitted_params, rings, amp, rad):
#     plt_color = plt.get_cmap(fitted_params.get('line_color', 'bone'))
#     max_amp = amp[rings].max() if rings.any() else 1
#
#     idx_ring = np.where(rings)[0]
#     angles_deg = np.linspace(5, 90, len(idx_ring), endpoint=True)
#
#     for i, r, a, ang_deg in zip(idx_ring, rad[rings], amp[rings], angles_deg):
#         color = plt_color(np.log10(max(a, 1e-3)) / np.log10(max_amp))
#
#         ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=0, theta2=90,
#                          color=color,
#                          lw=fitted_params.get('line_width', 1),
#                          ls=fitted_params.get('line_style', '--')))
#
#         if fitted_params.get('plot_id', False):
#             _place_ring_label(ax, r, ang_deg, i, fitted_params)
def _plot_fitted_rings(ax, fitted_params, rings, amp, rad):
    color_spec = fitted_params.get('line_color', 'bone')

    # --- strict colormap detection ---
    if color_spec in plt.colormaps():
        cmap = plt.get_cmap(color_spec)
        use_cmap = True
    else:
        use_cmap = False

    max_amp = amp[rings].max() if rings.any() else 1

    idx_ring = np.where(rings)[0]
    angles_deg = np.linspace(5, 90, len(idx_ring), endpoint=True)

    for i, r, a, ang_deg in zip(idx_ring, rad[rings], amp[rings], angles_deg):

        if use_cmap:
            color = cmap(np.log10(max(a, 1e-3)) / np.log10(max_amp))
        else:
            color = color_spec

        ax.add_patch(
            Arc(
                (0, 0),
                2 * r, 2 * r,
                theta1=0, theta2=90,
                color=color,
                lw=fitted_params.get('line_width', 1),
                ls=fitted_params.get('line_style', '--')
            )
        )

        if fitted_params.get('plot_id', False):
            _place_ring_label(ax, r, ang_deg, i, fitted_params)

def _plot_matched(ax, matched_params, fitted_params):
    """
    Overlay matched structural solutions on the plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    matched_params : dict
        Matching results including solutions and visualization settings.
    fitted_params : dict
        Fitted peak parameters used for filtering and positioning.
    """
    qxy, qz = np.array(fitted_params["q_xy"]), np.array(fitted_params["q_z"])
    amp, rad, rings = map(np.array, (fitted_params["amplitude"], fitted_params["radius"], fitted_params["is_ring"]))
    solution = matched_params['solution']

    # solution's peak lists hold each matched peak's stable fitted_peaks
    # id (see mlgidmatch_functions.py's solution2container), not its
    # position among amp/qxy/qz/rad/rings -- translate before indexing.
    fitted_ids = fitted_params.get('id')
    id_to_pos = {int(pid): pos for pos, pid in enumerate(fitted_ids)} if fitted_ids is not None else None

    intensity_threshold = fitted_params.get('intensity_threshold', 0)
    probability_threshold = matched_params.get('probability_threshold', 0)

    legend_flag = matched_params.get('legend', False)

    marker_cycle = cycle(matched_params.get('marker', ['o', 'x', 's']))
    size_cycle = cycle(matched_params.get('marker_size', [50]))
    face_cycle = cycle(matched_params.get('marker_facecolor', ['none']))
    edge_cycle = cycle(matched_params.get('marker_edgecolor', ['blue', 'green', 'red']))

    lw_cycle = cycle(matched_params.get('line_width', [1]))
    ls_cycle = cycle(matched_params.get('line_style', ['--']))
    lc_cycle = cycle(matched_params.get('line_color', ['blue', 'green', 'red']))
    text_color = matched_params.get('text_color', ['green', 'black', 'blue'])
    if isinstance(text_color, str):
        text_color = [text_color]
    tx_cycle = cycle(text_color)

    angles_deg = np.linspace(5, 90, len(amp[rings]), endpoint=True)

    for cif, h, k, l, probability, ind_list in solution:
        if probability < probability_threshold:
            continue
        ind_list = np.asarray(ind_list)
        if id_to_pos is not None:
            ind_list = np.array([id_to_pos[i] for i in ind_list.tolist() if i in id_to_pos], dtype=np.int64)
            if len(ind_list) == 0:
                continue

        ring_idx = ind_list[rings[ind_list]]
        peak_idx = ind_list[~rings[ind_list]]

        ring_idx = [i for i in ring_idx if amp[i] > intensity_threshold]
        peak_idx = [i for i in peak_idx if amp[i] > intensity_threshold]

        if not (ring_idx or peak_idx):
            continue
        lw = next(lw_cycle)

        # ---- segments ----
        if matched_params.get('plot_segments', True) and len(peak_idx) > 0:
            label = f"{cif.decode().split('.')[0]} {int(h), int(k), int(l)} {np.round(float(probability), 3)}"
            _plot_matched_segments(ax, matched_params, label, peak_idx, amp, qxy, qz,
                                   marker_cycle, size_cycle, face_cycle, edge_cycle, lw, tx_cycle)

        # ---- rings ----
        if matched_params.get('plot_rings', True) and len(ring_idx) > 0:
            label = f"{cif.decode().split('.')[0]} {np.round(float(probability), 3)}"
            _plot_matched_rings(ax, matched_params, label, ring_idx, amp, rad, angles_deg,
                                lw, ls_cycle, lc_cycle, tx_cycle)

    if legend_flag:
        ax.legend()
    # plt.show()


def _plot_matched_segments(ax, matched_params, label, peak_idx, amp, qxy, qz,
                           marker_cycle, size_cycle, face_cycle, edge_cycle, lw, tx_cycle):

    marker = next(marker_cycle)
    marker_size = next(size_cycle)
    marker_face = next(face_cycle)
    marker_edge = next(edge_cycle)
    tx = next(tx_cycle)

    if marker_edge in plt.colormaps():
        norm = LogNorm(vmin=max(amp[peak_idx].min(), 1e-3), vmax=amp[peak_idx].max())
        cmap = plt.get_cmap(marker_edge)
        colors = cmap(norm(amp[peak_idx]))
    else:
        colors = marker_edge

    ax.scatter(
        qxy[peak_idx],
        qz[peak_idx],
        facecolors=marker_face,
        edgecolors=colors,
        marker=marker,
        s=marker_size,
        label=label,
        linewidths=lw,
    )

    if matched_params.get('plot_id', False):
        for i in peak_idx:
            ax.text(qxy[i], qz[i], str(i),
                    ha='center', va='center',
                    fontsize=matched_params.get('text_size', 8),
                    clip_on=True,
                    color=tx)


def _plot_matched_rings(ax, matched_params, label, ring_idx, amp, rad, angles_deg,
                                lw, ls_cycle, lc_cycle, tx_cycle):

    ls = next(ls_cycle)
    lc = next(lc_cycle)
    tx = next(tx_cycle)


    if lc in plt.colormaps():
        cmap = plt.get_cmap(lc)
        max_amp = amp[ring_idx].max()
    else:
        cmap = None

    for i, ind in enumerate(ring_idx):

        r = rad[ind]
        a = amp[ind]
        ang_deg = angles_deg[i]

        if cmap is not None:
            color = cmap(np.log10(max(a, 1e-3)) / np.log10(max_amp))
        else:
            color = lc

        ax.add_patch(
            Arc(
                (0, 0),
                2 * r,
                2 * r,
                theta1=0,
                theta2=90,
                color=color,
                lw=lw,
                ls=ls,
                label=label
            )
        )
        label = None
        if matched_params.get('plot_id', False):
            _place_ring_label(ax, r, ang_deg, ind, matched_params, tx)

def _plot_tracked_peaks(plot_defaults, q_xy_all, q_z_all, frame_num_all, G_comps_list, axis_arr, label,
                            plot_params):
    with plt.rc_context(rc=plot_defaults):

        colors = plt.cm.tab20(np.linspace(0, 1, len(G_comps_list)))

        # ------------------------------------------------------------
        # Figure 1: qxy vs qz
        # ------------------------------------------------------------
        fig, ax = plt.subplots(constrained_layout=True)
        ax.set_box_aspect(1)

        for i, index in enumerate(G_comps_list):
            ax.plot(
                q_xy_all[index],
                q_z_all[index],
                plot_params.get('line_style', 'o-'),
                ms=plot_params.get('marker_size', 1),
                lw=plot_params.get('line_width', 0.5),
                color=colors[i],
            )

        ax.grid(True, alpha=0.3)

        ax.set_xlabel(r'$q_{xy}$ [$\mathrm{\AA}^{-1}$]')
        ax.set_ylabel(r'$q_{z}$ [$\mathrm{\AA}^{-1}$]')
        ax.set_aspect("equal")

        _save_plot_fig(fig, plot_params.get('plot_result', True),
                       plot_params.get('save_fig', False),
                       plot_params.get('path_to_save_fig', 'peak_tracking.png'),
                       suffix="_qxy_qz")

        # ------------------------------------------------------------
        # Figure 2: qxy evolution with frame number
        # ------------------------------------------------------------
        fig, ax = plt.subplots(constrained_layout=True)
        ax.set_box_aspect(1)

        for i, index in enumerate(G_comps_list):
            order = np.argsort(frame_num_all[index])

            ax.plot(
                frame_num_all[index][order],
                axis_arr[index][order],
                plot_params.get('line_style', 'o-'),
                ms=plot_params.get('marker_size', 1),
                lw=plot_params.get('line_width', 0.5),
                color=colors[i],
            )

        ax.set_xlabel("Frame #")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

        _save_plot_fig(fig, plot_params.get('plot_result', True),
                       plot_params.get('save_fig', False),
                       plot_params.get('path_to_save_fig', 'peak_tracking.png'),
                       suffix="_evolution")


def _plot_tracked_peaks_from_series(plot_defaults, series, label, line_width, line_style, marker_size,
                                    marker_styles, q_xy_range, q_z_range, axis_range, plot_result, save_fig,
                                    path_to_save_fig, return_fig):
    """Plots tracks grouped by matched CIF (one marker/color/legend entry
    per phase, 'unmatched' included) instead of one color per track, as two
    equally-sized subplots of one figure: q_xy vs q_z, and axis vs frame."""
    if marker_styles is None:
        marker_styles = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']

    groups = {}
    for s in series:
        groups.setdefault(s['CIF'], []).append(s)
    cif_names = sorted(groups.keys())
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(cif_names), 1)))

    with plt.rc_context(rc=plot_defaults):
        base_w, base_h = plt.rcParams['figure.figsize']
        fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(2 * base_w, base_h))
        ax1.set_box_aspect(1)
        ax2.set_box_aspect(1)

        ring_theta = np.linspace(0, np.pi / 2, 100)

        for i, cif in enumerate(cif_names):
            marker = marker_styles[i % len(marker_styles)]
            color = colors[i]
            labeled = False
            for j, s in enumerate(groups[cif]):
                ring_mask = s['is_ring']
                spot_mask = ~ring_mask

                if np.any(spot_mask):
                    ax1.plot(s['q_xy'][spot_mask], s['q_z'][spot_mask], marker=marker, linestyle=line_style,
                            ms=marker_size, lw=line_width, color=color,
                            label=cif if not labeled else None)
                    labeled = True

                for r in s['radius'][ring_mask]:
                    ax1.plot(r * np.cos(ring_theta), r * np.sin(ring_theta), linestyle=line_style,
                            lw=line_width, color=color, label=cif if not labeled else None)
                    labeled = True

                lbl = cif if j == 0 else None
                ax2.plot(s['frame_num'], s['axis'], marker=marker, linestyle=line_style,
                        ms=marker_size, lw=line_width, color=color, label=lbl)

        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel(r'$q_{xy}$ [$\mathrm{\AA}^{-1}$]')
        ax1.set_ylabel(r'$q_{z}$ [$\mathrm{\AA}^{-1}$]')
        ax1.set_aspect("equal")
        if q_xy_range is not None:
            ax1.set_xlim(q_xy_range)
        if q_z_range is not None:
            ax1.set_ylim(q_z_range)
        ax1.legend()

        ax2.set_xlabel("Frame #")
        ax2.set_ylabel(label)
        ax2.grid(True, alpha=0.3)
        if axis_range is not None:
            ax2.set_ylim(axis_range)
        ax2.legend()

        _save_plot_fig(fig, plot_result, save_fig, path_to_save_fig)

    if return_fig:
        return fig, (ax1, ax2)


def _save_plot_fig(fig, plot_result, save_fig, path_to_save_fig, suffix=""):
    if save_fig:
        if path_to_save_fig is None:
            raise ValueError("path_to_save_fig is not defined.")

        path = Path(path_to_save_fig)
        if suffix:
            path = path.with_name(f"{path.stem}_{suffix}{path.suffix}")

        path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(path, pad_inches=0.5, bbox_inches="tight")
        logging.info(f"Saved figure in {path.resolve()}")

        if not plot_result:
            plt.close(fig)

    if plot_result:
        plt.show()


def get_clims(img, lower_percentile=5, upper_percentile=95):
    """
    Estimate color limits for an image.

    Positive values are used if available. The limits are taken from the
    specified percentiles. If the percentile range collapses (vmin >= vmax),
    the full data range is used instead. If that still gives vmin <= 0 (no
    positive signal at all, e.g. a blocked-beam or fully masked frame), a
    small positive fallback range is used, since a caller passing these
    straight into matplotlib.colors.LogNorm requires vmin > 0.

    Parameters
    ----------
    img : ndarray
        Input image.
    lower_percentile : float, default=5
        Lower percentile used to estimate the minimum color limit.
    upper_percentile : float, default=95
        Upper percentile used to estimate the maximum color limit.

    Returns
    -------
    tuple of float
        (vmin, vmax)
    """
    positive = img[img > 0]

    if positive.size > 0:
        vmin, vmax = np.nanpercentile(
            positive,
            [lower_percentile, upper_percentile]
        )

        if vmin >= vmax:
            vmin = np.nanmin(positive)
            vmax = np.nanmax(positive)
    else:
        vmin = np.nanmin(img)
        vmax = np.nanmax(img)

    # A frame with no positive signal (blocked beam, fully masked) gives
    # vmin=vmax=0 here - LogNorm requires vmin > 0 and would otherwise
    # crash with "Invalid vmin or vmax" at plot time, aborting the caller.
    if vmin <= 0:
        vmin = 1e-10
        if vmax <= vmin:
            vmax = vmin * 10

    return vmin, vmax
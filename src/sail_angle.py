#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from numpy import *
import casadi as ca

def sail_angle(wind_angle, wind_speed, sail_stretching, limit_wind_speed=6, stall_deg=14.):
    """Calculate sail angle. Works with both numeric and CasADi symbolic inputs."""
    
    # Check if we're working with CasADi symbolic types
    is_symbolic = isinstance(wind_angle, (ca.SX, ca.MX, ca.DM)) or isinstance(wind_speed, (ca.SX, ca.MX, ca.DM))
    
    # Use appropriate trig functions
    if is_symbolic:
        sin_func, cos_func, sign_func, clip_func, abs_func = ca.sin, ca.cos, ca.sign, ca.fmin, ca.fabs
    else:
        sin_func, cos_func, sign_func, clip_func, abs_func = sin, cos, sign, clip, abs
    
    # opt_aoa = tan(wind_angle) * sail_stretching / 4
    opt_aoa = sin_func(wind_angle) / (cos_func(wind_angle) + .4 * cos_func(wind_angle)**2) * sail_stretching / 4
    
    if is_symbolic:
        # For symbolic: use ca.if_else
        opt_aoa = ca.if_else(ca.fabs(opt_aoa) > stall_deg/180.*pi, 
                             sign_func(wind_angle) * stall_deg/180.*pi, 
                             opt_aoa)
        # heading controllability at high wind speeds:
        fact = ca.if_else(wind_speed > limit_wind_speed, 
                         (limit_wind_speed / wind_speed)**2, 
                         1.0)
        opt_aoa *= fact
        # Clip and return absolute value using CasADi functions
        clipped = ca.fmax(-pi/2, ca.fmin(wind_angle - opt_aoa, pi/2))
        return ca.fabs(clipped)
    else:
        # Numeric path: use Python if
        if abs(opt_aoa) > stall_deg/180.*pi:
            opt_aoa = sign(wind_angle) * stall_deg/180.*pi
        # heading controllability at high wind speeds:
        if wind_speed > limit_wind_speed:
            fact = (limit_wind_speed / wind_speed)**2
            opt_aoa *= fact
        
        return abs(clip(wind_angle - opt_aoa, -pi/2, pi/2))

    

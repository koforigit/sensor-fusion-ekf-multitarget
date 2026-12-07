# ---------------------------------------------------------------------
# Project "Track 3D-Objects Over Time"
# Copyright (C) 2020, Dr. Antje Muntzinger / Dr. Andreas Haja.
#
# Purpose of this file : Kalman filter class
#
# You should have received a copy of the Udacity license together with this program.
#
# https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd013
# ----------------------------------------------------------------------
#

# imports
import numpy as np

# add project directory to python path to enable relative imports
import os
import sys
PACKAGE_PARENT = '..'
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))
import misc.params as params 

class Filter:
    '''Kalman filter class'''
    def __init__(self):
        self.dim_state = params.dim_state  # process model dimension (e.g. 6)
        self.dt = params.dt  # time increment
        self.q = params.q  # process noise variable for Kalman filter Q

    def F(self):
        ############
        # TODO Step 1: implement and return system matrix F
        ############
        # System matrix for constant velocity model in 3D
        dt = self.dt
        return np.matrix(
            [
                [1, 0, 0, dt, 0, 0],
                [0, 1, 0, 0, dt, 0],
                [0, 0, 1, 0, 0, dt],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ]
        ) 
        ############
        # END student code
        ############ 

    def Q(self):
        ############
        # TODO Step 1: implement and return process noise covariance Q
        ############
        # Process noise covariance matrix Q for constant velocity model in 3D
        dt = self.dt
        q = self.q

        q1 = ((dt**3) / 3) * q
        q2 = ((dt**2) / 2) * q
        q3 = dt * q

        return np.matrix(
            [
                [q1, 0, 0, q2, 0, 0],
                [0, q1, 0, 0, q2, 0],
                [0, 0, q1, 0, 0, q2],
                [q2, 0, 0, q3, 0, 0],
                [0, q2, 0, 0, q3, 0],
                [0, 0, q2, 0, 0, q3],
            ]
        )

        ############
        # END student code
        ############ 

    def predict(self, track):
        ############
        # TODO Step 1: predict state x and estimation error covariance P to next timestep, save x and P in track
        ############
        # Predict state and estimation error covariance to next timestep
        F = self.F()
        Q = self.Q()

        x = F * track.x
        P = F * track.P * F.T + Q

        track.set_x(x)
        track.set_P(P)
        ############
        # END student code
        ############ 

    def update(self, track, meas):
        ############
        # TODO Step 1: update state x and covariance P with associated measurement, save x and P in track
        ############
        # Update state and estimation error covariance with associated measurement
        H = meas.sensor.get_H(track.x)
        gamma = self.gamma(track, meas)
        S = self.S(track, meas, H)
        R = meas.R

        # Kalman gain K = P * H^T * S^-1
        K = track.P * H.T * np.linalg.inv(S)

        # State and covariance update
        x = track.x + K * gamma
        # I = np.identity(self.dim_state)
        I = np.matrix(np.identity(self.dim_state))
        # P = (I - K * H) * track.P
        # Edit - now using Joseph form to keep P Symmetric & preserve positive semidefinite-ness in floating point arithmetic
        I_KH = I - K * H
        P = I_KH * track.P * I_KH.T + K * R * K.T

        track.set_x(x)
        track.set_P(P)
        ############
        # END student code
        ############ 
        track.update_attributes(meas)
    
    def gamma(self, track, meas):
        ############
        # TODO Step 1: calculate and return residual gamma
        ############
        # Calculate measurement residual gamma = z - h(x)
        hx = meas.sensor.get_hx(track.x)
        return meas.z - hx

        ############
        # END student code
        ############ 

    def S(self, track, meas, H):
        ############
        # TODO Step 1: calculate and return covariance of residual S
        ############
        # Calculate residual covariance S = H * P * H^T + R
        R = meas.R
        return H * track.P * H.T + R
        
        ############
        # END student code
        ############ 
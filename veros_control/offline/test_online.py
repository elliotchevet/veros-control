import tempfile
from pathlib import Path
import unittest
import numpy as np
from veros_control.offline.online import HOURLY, OnlineFlux, rolling_features, corrected_fluxes
from veros_control.offline.dataset import FEATURES
from veros_control.offline.fit import save_model

class OnlineTests(unittest.TestCase):
    def test_rolling_features_match_daily_convention(self):
        a=np.broadcast_to(np.arange(24.)[:,None,None],(24,2,len(HOURLY))).copy()
        x=rolling_features(a,np.array([0.,90.]),np.array([0.,30.]),24)
        self.assertEqual(x.shape,(2,21))
        self.assertEqual(x[0,FEATURES.index('sst')],11.5)
        self.assertEqual(x[0,FEATURES.index('sst_range')],23.)
        self.assertEqual(x[0,FEATURES.index('mld_range')],23.)
        self.assertAlmostEqual(x[0,-2],np.sin(2*np.pi/360))
        self.assertAlmostEqual(x[1,FEATURES.index('sin_lon')],1.)

    def test_flux_gate_and_units(self):
        wet=np.array([[1,1,1,0]],bool)
        fields={k:np.full(wet.shape,v,dtype=float) for k,v in dict(qns_era5=-10,salt_flux_era5=2,salt_flux_restoring=3,qsw_era5=100).items()}
        r=corrected_fluxes(fields,np.array([[5,-2,-2,5]]),wet,np.array([[1,5,20,20.]]))
        np.testing.assert_array_equal(r['qns_applied'],[[-9,0,10,0]])
        np.testing.assert_array_equal(r['salt_flux_applied'],[[5,0,5,0]])
        np.testing.assert_array_equal(r['qsw_applied'],[[100,0,100,0]])
        self.assertEqual(r['qns_restoring'].sum(),0)

    def test_causal_schedule_and_restart(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            params=[(np.zeros((21,2),dtype='f4'),np.zeros(2,dtype='f4'))]+[(np.zeros((2,2),dtype='f4'),np.zeros(2,dtype='f4'))]*2+[(np.zeros((2,1),dtype='f4'),np.zeros(1,dtype='f4'))]
            save_model(root/'model.npz',params,(np.zeros(21),np.ones(21),7.,1.),dict(features=FEATURES,target='qns_restoring_applied'))
            args=(root/'model.npz',np.ones((2,1),bool),np.array([0.,90.]),np.array([30.]))
            full=OnlineFlux(*args)
            resumed=OnlineFlux(*args)
            for hour in range(40):
                fields={k:np.full((2,1),hour,dtype=float) for k in HOURLY}
                x=full.flux(hour);y=resumed.flux(hour)
                np.testing.assert_array_equal(x,y)
                self.assertEqual(x[0,0],0. if hour<24 else 7.)
                self.assertEqual(full.last_inference,-1 if hour<24 else hour//3*3)
                full.observe(hour,fields);resumed.observe(hour,fields)
                if hour in (16,28):
                    np.savez(root/'online.npz',**resumed.arrays())
                    resumed=OnlineFlux(*args,restart=root/'online.npz')
            np.testing.assert_array_equal(full.buffer,resumed.buffer)
            with self.assertRaises(ValueError):resumed.flux(39)

if __name__=='__main__':unittest.main()

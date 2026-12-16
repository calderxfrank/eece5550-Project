from ekf import ExtendedKalmanFilter
from run_offline import load_session, run

class OfflineEKF(ExtendedKalmanFilter):
    def wants_scan(self, utime):
        return False   # the EKF doesn't use LiDAR

f = OfflineEKF(output_csv="ekf_results.csv")
run(f, *load_session())
f.finish(plot_path="ekf_trajectory.png")
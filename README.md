# dronedetect

'''python
# Copyright 2012 Tom SF Haines

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import os.path
import math
from cv2 import kmeans
import numpy
import numpy as np
import backsub_dp_c
import matplotlib.pyplot as plt

backsub_dp_cl = None


class BackSubDP:

    def __init__(self, width, height, fps, cl=None):
        self.core = None
        self.auto_prior = 1.0  # 每次会自动更新先验
        self.param_lum_only = False
        self.setRecParam()  # recommended parameters
        self.fps = fps
        self.width = width
        self.height = height
        self.cl = cl  # 是否采用opencl
        self.noise_floor = None  # 记录每个频点的噪底

    def setLumOnly(self, lum_only=True):
        self.param_lum_only = lum_only

    def setAutoPrior(self, mult=1.0):
        self.auto_prior = mult

    def setPrior(
        self,
        weight=1.0,
        mean=numpy.array((0.5, 0.5, 0.5)),
        sd=numpy.array((2, 2, 2)),
    ):
        self.param_prior_count = weight
        self.param_prior_mu = mean
        self.param_prior_sigma2 = sd * sd

    def setDP(self, comp=30, conc=0.01, cap=128.0, weight=1.0):
        self.param_components = comp  # 最大成分数量
        self.param_concentration_ps = conc * 30.0  #
        self.param_cap = cap
        self.param_weight_ps = weight * 30.0

    def setHackDP(
        self, smooth=(0.0**2.0) / (255.0**2.0), sd_mult=0.6, min_weight=0.0001
    ):
        self.param_smooth = smooth  # 平滑度
        self.param_varMult = sd_mult * sd_mult  # 最小方差
        self.param_minWeight_ps = min_weight * 30.0  # 最小权重

    def setBP(self, threshold=0.1, half_life=500, iters=32):
        self.param_threshold = threshold
        self.param_half_life = half_life
        self.param_iterations = iters

    def setExtraBP(
        self, cert_limit=0.005, change_limit=1e-5, min_same_prob=0.1, change_mult=3.0
    ):
        self.param_cert_limit_pr = cert_limit
        self.param_change_limit_pr = change_limit
        self.param_min_same_prob = min_same_prob
        self.param_change_mult_pr = change_mult

    def setOnlyCL(self, minSize=32, maxLayers=8, itersPerLevel=6):
        self.param_minSize = minSize
        self.param_maxLayers = maxLayers
        self.param_itersPerLevel = itersPerLevel

    def setConComp(self, threshold=2):
        """连通区域大小"""
        self.param_con_comp_min = threshold

    def setCompCount(self, count_mass=0.1):
        self.param_com_count_mass = count_mass

    def setRecParam(self):
        self.setAutoPrior()
        self.setPrior()
        self.setDP()
        self.setHackDP()
        self.setBP()
        self.setExtraBP()
        self.setOnlyCL()
        self.setConComp()
        self.setCompCount()

    def nextFrame(self, frame):
        # Intial setup...
        if self.core == None:
            # 根据kmeans获取噪底 并且初始化
            from sklearn.cluster import KMeans

            kmeans = KMeans(n_clusters=2, random_state=0)
            kmeans.fit(frame.reshape(-1, 3))
            cls_center = np.sort(kmeans.cluster_centers_, axis=0)
            self.param_prior_mu = cls_center[0]

            self.core = backsub_dp_c.BackSubCoreDP()
            self.core.setup(self.width, self.height, self.param_components)

            # ======================== 设置噪底先验 ============================
            self.core.prior_count = self.param_prior_count
            self.core.set_prior_mu(
                self.param_prior_mu[0], self.param_prior_mu[1], self.param_prior_mu[2]
            )
            self.core.set_prior_sigma2(
                self.param_prior_sigma2[0],
                self.param_prior_sigma2[1],
                self.param_prior_sigma2[2],
            )

            self.core.cap = self.param_cap
            self.core.smooth = self.param_smooth

            pixel_ratio = 1
            self.core.threshold = self.param_threshold
            self.core.cert_limit = math.pow(self.param_cert_limit_pr, pixel_ratio)
            self.core.change_limit = math.pow(self.param_change_limit_pr, pixel_ratio)
            self.core.min_same_prob = self.param_min_same_prob
            self.core.change_mult = self.param_change_mult_pr * math.sqrt(pixel_ratio)
            self.core.half_life = self.param_half_life
            self.core.iterations = self.param_iterations
            self.core.con_comp_min = self.param_con_comp_min

            # ======================== 四通道输出初始化 ==========================
            self.prob = numpy.zeros((self.height, self.width), dtype=numpy.float32)
            self.mask = numpy.zeros((self.height, self.width), dtype=numpy.uint8)
            self.bg = numpy.zeros((self.height, self.width, 3), dtype=numpy.float32)
            self.cc = numpy.zeros((self.height, self.width, 3), dtype=numpy.float32)

        # Update temporarlly dependent parameters every frame, incase the frame rate is varying (e.g. webcam)...
        fps = 30
        self.core.concentration = self.param_concentration_ps / fps
        self.core.weight = self.param_weight_ps / fps
        self.core.minWeight = self.param_minWeight_ps / fps

        # Get the frame...
        if frame is None:
            return False

        # Check if we are automatically screwing with the prior - if so screw...
        if self.auto_prior is not None:
            # 计算当前帧的均值与方差
            mean = frame.mean(axis=0).mean(axis=0)
            var = numpy.square(frame).mean(axis=0).mean(axis=0) - mean**2.0
            var *= self.auto_prior  # 方差进行缩放保证随机性
            var = numpy.maximum(var, 1e-3)  # 至少大于门限值0.001
            # 更新先验 该先验可视为
            self.core.prior_update(mean[0], mean[1], mean[2], var[0], var[1], var[2])

        # 第一步 更新概率
        self.core.process(frame, self.prob)
        # 第二步 输出mask
        self.core.make_mask(frame, self.prob, self.mask)
        self.bgDirty = True
        self.ccDirty = True
        return True

    def fetch(self, channel=0):
        if channel == 0:
            return self.mask
        elif channel == 1:
            return self.prob
        elif channel == 2:
            if self.core == None:
                return None
            if self.bgDirty:  # 背景更新了
                self.core.background(self.bg)
                self.bgDirty = False
            return self.bg
        elif channel == 3:
            if self.core == None:
                return None
            if self.ccDirty:  # 成分更新了
                self.core.component_count(self.cc)
                self.ccDirty = False
            return self.cc
        elif channel == 4:
            component = np.zeros(shape=(self.height, self.width, 3), dtype=np.float32)
            count = np.zeros(shape=(self.height, self.width, 8), dtype=np.float32)
            self.core.get_component(component, count)
            return component[..., 0].reshape(
                -1,
            )

'''

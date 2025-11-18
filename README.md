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
// Copyright 2012 Tom SF Haines

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
#include <stdio.h>
#include <Python.h>
#include <structmember.h>
/* Use the modern NumPy C-API and suppress deprecated API warnings */
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <stdint.h>

#include <fcntl.h>
#include <string.h>
/* Disable some MSVC warnings about double->float truncation and conversions
  that are benign in this codebase; still prefer explicit casts where needed. */
#if defined(_MSC_VER)
#pragma warning(disable : 4305) /* truncation from double to float */
#pragma warning(disable : 4244) /* possible loss of data on conversion */
#pragma warning(disable : 4013) /* function undefined; assuming extern returning int */
#pragma warning(disable : 4819) /* file contains characters that cannot be represented */
#endif

#if defined(_WIN32) || defined(_WIN64)
/* Windows does not have sys/time.h; provide gettimeofday replacement */
#include <windows.h>
#include <time.h>
typedef long suseconds_t;
typedef struct timeval timeval; /* use timeval from system headers */

/* Gettimeofday replacement for Windows */
static int gettimeofday(struct timeval *tp, void *tzp)
{
  FILETIME ft;
  unsigned long long tmpres = 0;
  if (tp == NULL)
    return -1;
  GetSystemTimeAsFileTime(&ft);
  tmpres |= ft.dwHighDateTime;
  tmpres <<= 32;
  tmpres |= ft.dwLowDateTime;
  /* Convert from 100-nanosecond intervals since Jan 1, 1601 to seconds since Jan 1, 1970 */
  tmpres -= 116444736000000000ULL;
  tmpres /= 10; /* to microseconds */
  tp->tv_sec = (long)(tmpres / 1000000ULL);
  tp->tv_usec = (long)(tmpres % 1000000ULL);
  return 0;
}
#else
#include <sys/time.h>
#endif

#if defined(_WIN32) || defined(_WIN64)
/* Provide a drand48 replacement on Windows using rand_s for better randomness */
static double drand48(void)
{
  unsigned int r = 0;
  if (rand_s(&r) != 0)
  {
    /* fallback */
    return (double)rand() / ((double)RAND_MAX + 1.0);
  }
  return (double)r / ((double)UINT_MAX + 1.0);
}
#endif

// Impliments the prefered counter-based pseudo random number generator from the paper 'Parallel Random Numbers: As easy as 1,2, 3'. This is the Philox model with a counter consisting of 4 values and a key consisting of 2 values, each 32 bits, with 10 rounds. Input is 4 32 bit unsigned integers as a counter and 2 32 bit unsigned integers as keys. The idea is that each key gives you a new sequence, which you step through using the counter. Note that it is designed with this indexing structure such that you can assign the details arbitarily, and as long as you don't request the same counter/key combo twice you will get 'random' data. Typical use with a GPU is to have the counter increasing for each needed random input, whilst the key is set differently for each location the kernel is run, using get_global_id. You can just as easilly swap these roles around however. The original paper indicates that this algorithm passes a large battery of statistical tests for randomness, but this was implimented from scratch, without reference to the original authors code, so there is a risk of bugs which could cause significant bias in the results, so use at your own risk. Hasn't caused me any issues however, and I did run a (small) set of tests on it to verify it was returning a uniform distribution (p-values from binomial test done on each bucket of a histogram with 10 buckets, for multiple indexing strategies and sample counts.).
unsigned int mul_hi(unsigned int a, unsigned int b)
{
  uint64_t _a = a;
  uint64_t _b = b;

  return (_a * _b) >> 32;
}

// out is the counter on entry, the output when done.
void philox(unsigned int out[4], const unsigned int key[2])
{
  const unsigned int mult[2] = {0xCD9E8D57, 0xD2511F53};
  int rnd, i;

  // Iterate and do each round in turn, updating the counter before we finally return it (Indexing from 1 is conveniant for the Weyl sequence.)...
  for (rnd = 1; rnd <= 10; rnd++)
  {
    // Calculate key for this step, by applying the Weyl sequence on it...
    unsigned int keyWeyl[2];
    keyWeyl[0] = key[0] * rnd;
    keyWeyl[1] = key[1] * rnd;

    // Apply the s-blocks, also swap the r values between the s-blocks...
    unsigned int next[4];
    next[0] = out[1] * mult[0];
    next[2] = out[3] * mult[1];

    next[3] = mul_hi(out[1], mult[0]) ^ keyWeyl[0] ^ out[0];
    next[1] = mul_hi(out[3], mult[1]) ^ keyWeyl[1] ^ out[2];

    // Prepare for the next step...
    for (i = 0; i < 4; i++)
      out[i] = next[i];
  }
}

// Wrapper for the above - bit inefficient as it only uses part of the 'random' data...
// (counter is trashed.)
float uniform(unsigned int counter[4], const unsigned int key[2])
{
  philox(counter, key);
  return ((float)counter[0]) / ((float)0xffffffff);
}

typedef struct Component Component;

struct Component
{
  // The parameters of the prior, for each colour channel, except for count which is shared. These are actually offsets from the prior parameters, so it will degrade back to the prior with time.
  float count;
  float mu[3];
  float sigma2[3]; // Actually divided by count, to make degradation simple.
};

typedef struct Pixel Pixel;

struct Pixel
{
  // The status of a pixel for the belief propagation labeling algorithm that thresholds and regularises the probability map to generate an actual mask...
  // For direction indices use 0=+ve x, 1=+ve y, 2=-ve x, 3 =-ve y.
  // Everything is done in terms of the background, as offsets in negative log probability space from foreground. This in effect means the cost values for foreground are stuck at 0, as all equations involve sums, which makes things very simple to evaluate. During evaluation a checkerboard update is used, hence why only input messages are stored.

  float bgCost;        // negative log probability of assigning this pixel to background as an offset from the negative log probability of assigning this pixel to foreground.
  float changeCost[4]; // negative log probability of assigning a different label to a neighbour as an offset from the negative log probability of assigning the same label.

  float in[4]; // The 4 incomming messages from the 4 neighbours - negative log probability of assigning background as offsets from the negative log probability of assigning foreground.

  int count;            // Number of pixels this is associated with - used to perform connected components. 用于计算连通区域大小
  struct Pixel *parent; // Used for a disjoint set data structure during connected components.
};

// Used for the disjoint set data structure - given a pixel returns its parent; does path shortening...
Pixel *GetParentPixel(Pixel *p)
{
  if (p->parent == 0)
    return p;
  else
  {
    Pixel *ret = GetParentPixel(p->parent);
    p->parent = ret;
    return ret;
  }
}

typedef struct BackSubCoreDP BackSubCoreDP;

struct BackSubCoreDP
{
  PyObject_HEAD

  int width;
  int height;
  int component_cap; // Maximum number of mixture components per pixel
  int frame;

  Component *comp;    // 每个像素位置的成分数组 其中第1个成分表示该像素的噪底
  // 对应论文公式9 高斯分布均值与方差的先验参数
  float prior_count;     // Prior parameters for the Dirichlet processes Gaussian mixture model's Gaussians - a student-t distribution basically.
  float prior_mu[3];     // 表示所有频点共享噪底
  float prior_sigma2[3]; // 当前噪底的可信度

  float degradation;   // Each frame the count for all samples is multiplied by this value, so old information degrades. 衰退因子
  float concentration; // Concentration for the DP at each pixel. DP过程的\alpha
  float cap;           // Maximum amount of weight that can be assigned to any given component, to prevent the model getting too certain - an alternative to degradation.

  float smooth;    // Individual pixels are assumed to be the mean of a Gaussian with this variance.
  float weight;    // Multiplier of pixel weight.
  float minWeight; // Minimum weight allowed for a pixel.

  float *temp; // Temporary buffer of size compCap used to cache multinomial over components. 用于在多个组成成分中随机采样模拟多项式分布

  float threshold;     // Threshold for mask generation - converted into a prior and used in a fully Bayesian sense. 前景背景的先验概率 默认为.5
  float cert_limit;    // Limit on how extreme the probability of assignment can be.
  float change_limit;  // Limit on how extreme the probability of a change can get.
  float min_same_prob; // At least one of the probabilities for the neighbours of a pixel being identical must be this high - distance is multiplied if needed... 论文公式8邻居标签相等的最小值
  float change_mult;   // Multiplier of change values, to fine tune the relative strength of regularisation versus the per-pixel model.
  float half_life;     // At what colourmetric difference the probability of two adjacent pixels having the same label is 0.5, i.e. at which point they are considered sufficiently different to pass no information between each other.
  int iterations;      // Number of iterations to do for bp mask creation. BP迭代次数

  int con_comp_min; // For connected components, which is run after the bp step - any foreground segment smaller than the given size is removed. 最小连通区域大小

  int minSize;          // Minimum size for a level - basically how small the hierachy downsamples to.
  int itersPerLevel;    // Iterations per level for hierachical BP.
  float com_count_mass; // Amount of probability mass to use for counting the number of components for each pixel. 每个像素计算显著成分数量时所占比例 默认9%

  Pixel *pixel; // Array of pixel objects, for the bp masking and regularisation step, and also the connected components step.
};

Component *GetComponent(BackSubCoreDP *obj, int y, int x, int c)
{
  // 获取(x,y)像素点对应第C个组成成分对象
  return &obj->comp[(y * obj->width + x) * obj->component_cap + c];
}

static PyObject *BackSubCoreDP_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
  BackSubCoreDP *self = (BackSubCoreDP *)type->tp_alloc(type, 0);

  if (self != NULL) // 对象创建成功
  {
    int i;

    self->width = 0;
    self->height = 0;
    self->component_cap = 0;
    self->frame = 0;

    self->comp = NULL;
    // 高斯分布均值方差的先验
    self->prior_count = 1.0f;
    for (i = 0; i < 3; i++)
      self->prior_mu[i] = 0.f;
    for (i = 0; i < 3; i++)
      self->prior_sigma2[i] = 0.05f;
    // 不衰退
    self->degradation = 1.0f;
    // DP中的\alpha=0.2
    self->concentration = 0.2f;
    // 权重截断为128，持续128/30fps = 4min
    self->cap = 128.0f;

    self->smooth = 0.0f / (255.0f * 255.0f);
    // 对应论文公式2中的w
    self->weight = 1.0f;
    // 每个样本的最小权重
    self->minWeight = 0.01f;

    self->temp = NULL;
    // BP过程相关参数
    self->threshold = 0.5f;
    self->cert_limit = 0.01f;
    self->change_limit = 0.01f;
    self->min_same_prob = 0.95f;
    self->change_mult = 3.5f;
    // 论文公式8中的h
    self->half_life = 0.1f;
    // BP迭代次数固定为16
    self->iterations = 16;
    // 最小连通区域 0表示不考虑连通区域大小
    self->con_comp_min = 0;
    // 在图像尺寸为8*8大小
    self->minSize = 8;
    self->itersPerLevel = 4;
    // 各像素位置计算主成分占据整个概率空间为0.9
    self->com_count_mass = 0.9f;

    self->pixel = NULL;
  }

  return (PyObject *)self;
}

static void BackSubCoreDP_dealloc(BackSubCoreDP *self)
{
  // 对象析构函数
  free(self->comp);
  free(self->temp);
  free(self->pixel);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyMemberDef BackSubCoreDP_members[] =
    {
        {"width", T_INT, offsetof(BackSubCoreDP, width), READONLY, "width of each frame"},
        {"height", T_INT, offsetof(BackSubCoreDP, height), READONLY, "height of each frame"},
        {"component_cap", T_INT, offsetof(BackSubCoreDP, component_cap), READONLY, "Maximum number of components allowed in the Dirichlet process assigned to each pixel."},
        {"prior_count", T_FLOAT, offsetof(BackSubCoreDP, prior_count), 0, "The number of samples the prior on each Gaussian is worth."},
        {"degradation", T_FLOAT, offsetof(BackSubCoreDP, degradation), 0, "The degradation of previous evidence, i.e. previous weights are multiplied by this term every frame. You can calculate the a value of this to acheive a half life of a given number of frames using degradation=0.5^(1/frames). Not supported by OpenCL version."},
        {"concentration", T_FLOAT, offsetof(BackSubCoreDP, concentration), 0, "The concentration used by the Dirichlet processes."},
        {"cap", T_FLOAT, offsetof(BackSubCoreDP, cap), 0, "The maximum weight that can be assigned to any given Dirichlet process - a limit on certainty. On reaching the cap *all* component weights are divided so the cap is maintained."},
        {"smooth", T_FLOAT, offsetof(BackSubCoreDP, smooth), 0, "Each sample is assumed to have a variance of this parameter - acts as a regularisation parameter to prevent extremelly pointy distributions that don't handle the occasional noise well. Not supported by OpenCL version."}, // 保证每个成分的方差超过一定的门限
        {"weight", T_FLOAT, offsetof(BackSubCoreDP, weight), 0, "Multiplier for the weight used when adding new samples to the background distribution."},
        {"minWeight", T_FLOAT, offsetof(BackSubCoreDP, minWeight), 0, "Minimum weight for a new sample - used to avoid ignoring information completly."},
        {"threshold", T_FLOAT, offsetof(BackSubCoreDP, threshold), 0, "Threshold for the mask creation - gets converted into a prior for belief propagation, so this is not a hard limit."},
        {"cert_limit", T_FLOAT, offsetof(BackSubCoreDP, cert_limit), 0, "The probability of a pixel label assignment from the per-pixel density estimates is limited to be between this and one minus this."},
        {"change_limit", T_FLOAT, offsetof(BackSubCoreDP, change_limit), 0, "The probability of a pixel label change is capped between this value and one minus this value, to prevent extreme costs."},
        {"min_same_prob", T_FLOAT, offsetof(BackSubCoreDP, min_same_prob), 0, "For each pixel its probability of being identical to neighbours must, for at least one neighbour, not drop below this value. If needed the distances are scaled down to acheive this."},
        {"change_mult", T_FLOAT, offsetof(BackSubCoreDP, change_mult), 0, "Multiplier of the regularisation cost for changing label used to adjust the relative strength between the per-pixel model and the regularisation."},
        {"half_life", T_FLOAT, offsetof(BackSubCoreDP, half_life), 0, "The colourmetric distance between adjacent pixels after which they stop passing information between each other, because the probability of them being the same drops to 0.5."},
        {"iterations", T_INT, offsetof(BackSubCoreDP, iterations), 0, "Number of belief propagation iterations to do when creating a mask. Not supported by OpenCL version."},
        {"con_comp_min", T_INT, offsetof(BackSubCoreDP, con_comp_min), 0, "Sets the minimum foreground segment size in the final output - any that is less than this will be set as background. Not supported by OpenCL version."},
        {"minSize", T_INT, offsetof(BackSubCoreDP, minSize), 0, "Minimum size of either dimension when constructing the hierachy - the smallest level will get as close as possible without breaking this limit. Not supported by C version."},
        {"itersPerLevel", T_INT, offsetof(BackSubCoreDP, itersPerLevel), 0, "Number of iterations to do for each level of the BP hierachy. Not supported by C version."},
        {"com_count_mass", T_FLOAT, offsetof(BackSubCoreDP, com_count_mass), 0, "Amount of probability to consider when calculating how many mixture components a pixel has, to compensate for the fact the correct answer is infinity. Not avaliable in C version."},
        {NULL}};

static PyObject *BackSubCoreDP_setup(BackSubCoreDP *self, PyObject *args)
{
  int width, height, comp_cap;
  if (!PyArg_ParseTuple(args, "iii", &width, &height, &comp_cap))
    return NULL;
  // 开辟内存空间
  Component *newComp = (Component *)malloc(width * height * comp_cap * sizeof(Component));
  float *newTemp = (float *)malloc(comp_cap * sizeof(float));
  Pixel *newPixel = (Pixel *)malloc(width * height * sizeof(Pixel));

  if ((newComp == NULL) || (newTemp == NULL) || (newPixel == NULL))
  {
    free(newComp);
    free(newTemp);
    free(newPixel);
    PyErr_NoMemory();
    return NULL;
  }

  free(self->comp);
  self->comp = newComp;
  free(self->temp);
  self->temp = newTemp;
  free(self->pixel);
  self->pixel = newPixel;

  self->width = width;
  self->height = height;
  self->component_cap = comp_cap;

  int i, y, x, c;
  Pixel *targ = self->pixel;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      for (c = 0; c < self->component_cap; c++)
      {
        // 每个频点的信号分量 间隔3dB
        Component* comp = GetComponent(self, y, x, c);
        comp->count = 1.0;
        for (i = 0; i < 3; i++){
          comp->mu[i] = c * 2.0f;  // 先验均值默认为0
          if (c > 0) comp->mu[i] += 2.0f;
          comp->sigma2[i] = 0.5f;  // 默认采用先验方差
        }

      }
      // BP算法信息
      for (c = 0; c < 4; c++)
        targ->in[c] = 0.0;
      ++targ;
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

// Setters for the prior vectors...
static PyObject *BackSubCoreDP_set_prior_mu(BackSubCoreDP *self, PyObject *args)
{
  if (!PyArg_ParseTuple(args, "fff", &(self->prior_mu[0]), &(self->prior_mu[1]), &(self->prior_mu[2])))
    return NULL;

  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *BackSubCoreDP_set_prior_sigma2(BackSubCoreDP *self, PyObject *args)
{
  if (!PyArg_ParseTuple(args, "fff", &(self->prior_sigma2[0]), &(self->prior_sigma2[1]), &(self->prior_sigma2[2])))
    return NULL;

  Py_INCREF(Py_None);
  return Py_None;
}

// Given a new mean and variance this updates the prior, such that it does not distort the model - for use if changes are to be made during runtime...
static PyObject *BackSubCoreDP_prior_update(BackSubCoreDP *self, PyObject *args)
{
  // Extract the 2 parameters...
  float mean[3];
  float var[3];
  if (!PyArg_ParseTuple(args, "ffffff", &mean[0], &mean[1], &mean[2], &var[0], &var[1], &var[2]))
    return NULL;

  // Calculate the change required for each component, update the actual prior...
  // 第一步 更新全局先验
  int com;
  float deltaMean[3];
  float deltaVar[3];
  for (com = 0; com < 3; com++)
  {
    // 给定均值与方差相比已有均值与方差的差异值
    deltaMean[com] = mean[com] - self->prior_mu[com];
    deltaVar[com] = var[com] - self->prior_sigma2[com];
    // 更新均值与方差
    self->prior_mu[com] = mean[com];
    self->prior_sigma2[com] = var[com];
  }

  // Update the components...
  // 第二步 更新每个成分的先验
  int total = self->width * self->height * self->component_cap;
  Component *targ = self->comp;
  while (total > 0)
  {
    if (targ->count > 1e-2)
    {
      for (com = 0; com < 3; com++)
      {
        targ->mu[com] -= deltaMean[com];
        targ->sigma2[com] -= deltaVar[com] / targ->count;
      }
    }

    ++targ;
    --total;
  }

  Py_INCREF(Py_None);
  return Py_None;
}

// Calculates the probability of the given rgb sample being drawn from the given component. Does not factor in the weighting of the component...
// (Includes some funky optimisations and approximations - doesn't look anything like the multiplication of 3 student-t distribution pdf's, but it is.)
float probComponent(BackSubCoreDP *self, Component *com, float *rgb)
{
  int i;

  // Calculate the parameters for the t-distributions...
  float n;
  float mean[3];
  float var[3];

  n = self->prior_count + com->count;
  float nMult = (n + 1) / (n * n);
  for (i = 0; i < 3; i++)
  {
    mean[i] = self->prior_mu[i] + com->mu[i];
    var[i] = nMult * (self->prior_sigma2[i] + com->count * com->sigma2[i]);
  }

  // Calculate the shared parts of the student-t distribution - the normalising constant basically...
  float term = 0.5f * (n + 1);  // (ν + 1)/2
  float log_prob = 0.f;

  // Evaluate the student-t distribution for each of the colour channels...
  float evalCore = 1.0;
  for (i = 0; i < 1; i++)
  {
    float delta = rgb[i] - mean[i];
    evalCore = 1.0 + (delta * delta / (n * var[i]));
    log_prob -= term * logf(evalCore);
    log_prob -= 0.5f * logf(var[i]);
    log_prob += logf(0.39894228040143276f);
  }

  // Return the multiplication of the terms, i.e. assume independence...
  float prob = expf(log_prob);
  return (prob > 1.0f) ? 1.0f : (prob < 0.0f) ? 0.0f : prob;
}

static PyObject *BackSubCoreDP_process(BackSubCoreDP *self, PyObject *args)
{
  // Get the input and output numpy arrays...
  PyArrayObject *image;
  PyArrayObject *pixProb;
  if (!PyArg_ParseTuple(args, "O!O!", &PyArray_Type, &image, &PyArray_Type, &pixProb))
    return NULL;

  // Iterate them, processing each pixel in turn...
  int i, y, x, c;
  self->frame += 1;
  // printf("%f\n", self->prior_mu[0]);

  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      // Extract the relevant addresses - we assume we can index rgb as [0],[1] and [2]...
      char *image_data = (char *)PyArray_DATA(image);
      char *pix_data = (char *)PyArray_DATA(pixProb);
      npy_intp *image_strides = PyArray_STRIDES(image);
      npy_intp *pix_strides = PyArray_STRIDES(pixProb);
      float *rgb = (float *)(image_data + y * image_strides[0] + x * image_strides[1]);
      float *prob = (float *)(pix_data + y * pix_strides[0] + x * pix_strides[1]);
      // First pass over the pixels components - calculate the probability of assignment to each component and degrade the counts, whilst summing some useful values and finding a victim to replace if a new component is created...    
      float probSig = 0., countSig = 0., probSigMax = 0.;
      float probBg = 0., countBg = 0.;

      // 记录占比最小的成分索引与比重，以及占比最大的权重
      int lowIndex = 0;
      for (c = 0; c < self->component_cap; c++)
      {
        Component *com = GetComponent(self, y, x, c);
        float prob = probComponent(self, com, rgb);
        // if (x == 70 && y == 0) {
        //   printf("c, mu, rgb, prob: %i, %f, %f, %f\n", c, com->mu[0], rgb[0], prob);
        // }
        self->temp[c] = com->count * prob;
        if (c == 0) {
          probBg += self->temp[c];
          countBg += com->count;
        }
        else {
          probSig += self->temp[c];
          countSig += com->count;
          if (prob > probSigMax) probSigMax = prob;
        }
        // 每个成分按照一定比例进行衰减
        com->count *= self->degradation;
      }
      // 背景的似然概率 是否考虑背景概率 大于等于 信号概率
      *prob = probBg/countBg / (probBg/countBg + probSigMax);
      // printf("prob1, %f\t", *prob);
      // 后验概率 = 先验概率 * 似然概率
      // *prob = *prob * countBg / (*prob * countBg + 1.0 * countSig);
      // printf("prob2, %f\n", *prob);

      // 当前样本出现的概率
      float weight = (probBg + probSig) / (countBg + countSig);
      weight *= self->weight;
      if (weight < self->minWeight)
        weight = self->minWeight;

      // Draw a random number, for selecting a component...
      float r = (probSig + probBg) * drand48();
      int home = 0;
      for (c = 0; c < self->component_cap; c++)
      {
        r -= self->temp[c];
        if (r < 0.0)
        {
          Component *com = GetComponent(self, y, x, c);
          home = c;
          float trueCount = self->prior_count + com->count;
          for (i = 0; i < 3; i++)
          {
            float trueMu = self->prior_mu[i] + com->mu[i];
            float trueSigma2 = self->prior_sigma2[i] + com->count * com->sigma2[i];

            float diff = rgb[i] - trueMu;
            com->mu[i] = (trueCount * trueMu + weight * rgb[i]) / (trueCount + weight);
            com->sigma2[i] = trueSigma2 + weight * self->smooth + trueCount * weight * diff * diff / (trueCount + weight);
            com->mu[i] -= self->prior_mu[i];
            com->sigma2[i] = (com->sigma2[i] - self->prior_sigma2[i]) / (com->count + weight);
          }
          com->count += weight;
          break;
        }
      }

      // Apply the cap if needed...
      float top = GetComponent(self, y, x, home)->count;
      if (top > self->cap)
      {
        float mult = self->cap / top;
        for (c = 1; c < self->component_cap; c++)
        {
          Component *com = GetComponent(self, y, x, c);
          com->count *= mult;
        }
      }
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *BackSubCoreDP_light_update(BackSubCoreDP *self, PyObject *args)
{
  // Extract the 3 parameters...
  float mult[3];
  if (!PyArg_ParseTuple(args, "fff", &mult[0], &mult[1], &mult[2]))
    return NULL;

  // Iterate every single component and update the effective mean, taking the offset into account...
  int y, x, c, col;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      for (c = 0; c < self->component_cap; c++)
      {
        Component *com = GetComponent(self, y, x, c);
        for (col = 0; col < 3; col++)
        {
          float est = (com->mu[col] + self->prior_mu[col]) + mult[col]; // 当前成分的均值
          com->mu[col] = est - self->prior_mu[col];
        }
      }
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *BackSubCoreDP_background(BackSubCoreDP *self, PyObject *args)
{
  PyArrayObject *image;
  if (!PyArg_ParseTuple(args, "O!", &PyArray_Type, &image))
    return NULL;

  int y, x, c, i;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      char *image_data = (char *)PyArray_DATA(image);
      npy_intp *image_strides = PyArray_STRIDES(image);
      float *rgb = (float *)(image_data + y * image_strides[0] + x * image_strides[1]);
      Component *com = GetComponent(self, y, x, 0);
      for (i = 0; i < 3; i++)
        rgb[i] = self->prior_mu[i] + com->mu[i];
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *BackSubCoreDP_make_mask(BackSubCoreDP *self, PyObject *args)
{
  int i, y, x, d, c;

  // Get the input and output numpy arrays...
  PyArrayObject *image;
  PyArrayObject *pixProb;
  PyArrayObject *mask;
  if (!PyArg_ParseTuple(args, "O!O!O!", &PyArray_Type, &image, &PyArray_Type, &pixProb, &PyArray_Type, &mask))
    return NULL;

  // Convert the threshold into a two label prior, as an offset to the background offset...
  float priorOffset = log(1.0 - self->threshold) - log(self->threshold);

  // Fill in the pixel object with the relevant details extracted from the image and pixProb information...
  Pixel *targ = self->pixel;
  static const int dir_offset_x[] = {1, 0, -1, 0};
  static const int dir_offset_y[] = {0, 1, 0, -1};

  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      // Extract the relevant addresses - we assume we can index rgb as [0],[1] and [2]...
      char *image_data = (char *)PyArray_DATA(image);
      char *pix_data = (char *)PyArray_DATA(pixProb);
      npy_intp *image_strides = PyArray_STRIDES(image);
      npy_intp *pix_strides = PyArray_STRIDES(pixProb);
      float *rgb = (float *)(image_data + y * image_strides[0] + x * image_strides[1]);
      float *prob = (float *)(pix_data + y * pix_strides[0] + x * pix_strides[1]);
      // Calculate the relative nlp of making this a background pixel... P表示属于背景的概率
      float p = *prob;
      if (p < self->cert_limit)
        p = self->cert_limit;
      float omp = 1.0 - *prob;  // 属于前景的概率
      if (omp < self->cert_limit)
        omp = self->cert_limit;
      // 属于背景的能量 背景出现概率越大，当前像素属于背景的概率越大 则背景能量越大
      targ->bgCost = priorOffset + log(p / omp);

      // Fill in the distances from this pixel to its four neighbours, storing them in its change cost information - we convert them to actual nll change costs in the next step...
      for (d = 0; d < 4; d++)
      {
        int ox = x + dir_offset_x[d];
        int oy = y + dir_offset_y[d];
        if ((ox >= 0) && (ox < self->width) && (oy >= 0) && (oy < self->height))
        {
          // 始终向右向下完成信念传播，避免重复计算
          if (d >= 2)
          {
            Pixel *other = self->pixel + self->width * oy + ox;
            targ->changeCost[d] = other->changeCost[(d + 2) % 4];
          }
          else
          {
            char *image_data = (char *)PyArray_DATA(image);
            npy_intp *image_strides = PyArray_STRIDES(image);
            float *rgb2 = (float *)(image_data + oy * image_strides[0] + ox * image_strides[1]);
            float dist = 0.0;
            for (c = 0; c < 3; c++)
            {
              float delta = rgb[c] - rgb2[c];
              dist += delta * delta;
            }
            dist = sqrt(dist);
            // 如果距离小于h 则记录 否则截断
            if (dist < self->half_life)
              targ->changeCost[d] = dist;
            else
              targ->changeCost[d] = self->half_life;
          }
        }
        else
        {
          // 边界情况下也截断
          targ->changeCost[d] = self->half_life;
        }
        // 邻居节点的incoming message初始化为0
        targ->in[d] = 0.0;
      }

      // Move to next...
      ++targ;
    }
  }

  targ = self->pixel;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      // Find the closest distance...
      // 距离越小 相邻标签相同的概率越大 论文公式8要求保证最低的相同概率利用该门限值计算得到m，其中m默认为1
      float minDist = targ->changeCost[0];
      for (d = 1; d < 4; d++)
      {
        if (targ->changeCost[d] < minDist)
          minDist = targ->changeCost[d];
      }

      // Generate a multiplier for distance to acheive the min_same_prob requirement...
      // 论文8中P(l_a = l_b) 必须大于等于设置门限self->min_same_prob --> 根据m*d必须小于等于下式中的minDistTarget
      float minDistTarget = (self->half_life / self->min_same_prob) - self->half_life;
      float distMult = (minDist < minDistTarget) ? 1.0 : (minDistTarget / minDist);

      // Convert the distances into nll offsets of changing class relative to remaining the same...
      for (d = 0; d < 4; d++)
      {
        // 论文公式8,不同之处在于此处计算的是不相等概率即1-p
        float changeProb = 1.0 - (self->half_life / (self->half_life + distMult * targ->changeCost[d]));
        // 不相等要求不小于最低概率门限值 保证数值计算稳定性
        if (changeProb < self->change_limit)
          changeProb = self->change_limit;
        // 变化所需的changecost = 负对数似然 (不变的概率/变化的概率) * 权重
        targ->changeCost[d] = self->change_mult * log((1.0 - changeProb) / changeProb);
      }

      // Move to next...
      ++targ;
    }
  }

  // Iterate passing messages the given number of times - we hope for convergance...
  // 开始BP信念传播迭代
  for (i = 0; i < self->iterations; i++)
  {
    // 奇偶次迭代分别从奇偶位置开始
    targ = self->pixel;
    if ((i % 2) != 0)
      ++targ;
    // 每次迭代交替考虑奇偶列
    for (y = 0; y < self->height; y++)
    {
      for (x = ((y + i) % 2); x < self->width; x += 2)
      {
        // 属于背景的cost【自身】
        float base = targ->bgCost;
        // 邻居4个节点传递来的cost【邻居】
        for (d = 0; d < 4; d++)
          base += targ->in[d];
        // 更新当前节点的信念至周围节点的信念
        for (d = 0; d < 4; d++)
        {
          int dx = x + dir_offset_x[d];
          int dy = y + dir_offset_y[d];
          // 情况1： 边界内
          if ((dx >= 0) && (dx < self->width) && (dy >= 0) && (dy < self->height))
          {
            Pixel *dest = self->pixel + self->width * dy + dx;
            // 反方向
            int dd = (d + 2) % 4;
            // 去除该邻居节点传递来的信息
            float bgOffset = base - targ->in[d];

            // cost_<dest state>_<targ state>.
            float costFG_FG = 0.0;
            float costFG_BG = targ->changeCost[d] + bgOffset;
            float costBG_FG = targ->changeCost[d];
            float costBG_BG = bgOffset;

            float costFG = (costFG_FG < costFG_BG) ? costFG_FG : costFG_BG;
            float costBG = (costBG_FG < costBG_BG) ? costBG_FG : costBG_BG;

            dest->in[dd] = costBG - costFG;
          }
        }

        targ += 2;
      }
    }
  }

  // Extract the mask from the final set of messages...
  targ = self->pixel;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      float val = targ->bgCost;
      for (d = 0; d < 4; d++)
        val += targ->in[d];

      char *mask_data = (char *)PyArray_DATA(mask);
      npy_intp *mask_strides = PyArray_STRIDES(mask);
      unsigned char *m = (unsigned char *)(mask_data + y * mask_strides[0] + x * mask_strides[1]);
      // 能量小于0则表示为前景，否则为背景
      if (val < 0.0)
        *m = 1;
      else
        *m = 0;
      // 移至下个节点
      ++targ;
    }
  }

  // If requested do connected components on the resulting mask... 要求连通区域超过某个门限
  if (self->con_comp_min > 1)
  {
    // Initialise the forest...
    targ = self->pixel;
    for (y = 0; y < self->height; y++)
    {
      for (x = 0; x < self->width; x++)
      {
        targ->count = 1;  // 计数器初始化为1
        targ->parent = 0; // 父节点初始化为空
        ++targ;
      }
    }

    // Use the disjoint set data structure to find the connected regions...
    targ = self->pixel;
    for (y = 0; y < self->height; y++)
    {
      for (x = 0; x < self->width; x++)
      {
        char *mask_data = (char *)PyArray_DATA(mask);
        npy_intp *mask_strides = PyArray_STRIDES(mask);
        unsigned char *m = (unsigned char *)(mask_data + y * mask_strides[0] + x * mask_strides[1]);
        if (m[0] == 1)
        {
          // Merge right...
          if (((x + 1) < self->width) && (m[mask_strides[1]] == 1))
          {
            Pixel *h1 = GetParentPixel(targ);
            Pixel *h2 = GetParentPixel(targ + 1);

            if (h1 != h2)
            {
              h2->parent = h1;
              h1->count += h2->count;
            }
          }

          // Merge down...
          if (((y + 1) < self->height) && (m[mask_strides[0]] == 1))
          {
            Pixel *h1 = GetParentPixel(targ);
            Pixel *h2 = GetParentPixel(targ + self->width);

            if (h1 != h2)
            {
              h2->parent = h1;
              h1->count += h2->count;
            }
          }
        }
        ++targ;
      }
    }

    // Iterate and make background all foreground pixels that belong to small segments...
    targ = self->pixel;
    for (y = 0; y < self->height; y++)
    {
      for (x = 0; x < self->width; x++)
      {
        if (GetParentPixel(targ)->count < self->con_comp_min) // 连通区域大小低于门限，则将其设置为背景
        {
          char *mask_data = (char *)PyArray_DATA(mask);
          npy_intp *mask_strides = PyArray_STRIDES(mask);
          unsigned char *m = (unsigned char *)(mask_data + y * mask_strides[0] + x * mask_strides[1]);
          *m = 0;
        }
        ++targ;
      }
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *BackSubCoreDP_set_component(BackSubCoreDP *self, PyObject *args)
{
  PyArrayObject *prior_mu;
  if (!PyArg_ParseTuple(args, "O!", &PyArray_Type, &prior_mu))
    return NULL;

  int y, x, c, i;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      char *data = (char *)PyArray_DATA(prior_mu);
      npy_intp *strides = PyArray_STRIDES(prior_mu);
      for (c = 0; c < self->component_cap; c++)
      {
        float *mu = (float *)(data + y * strides[0] + x * strides[1] + c * strides[2]);
        Component *com = GetComponent(self, y, x, c);
        for (i = 0; i < 3; i++)
          com->mu[i] = ((mu[i]) - self->prior_mu[i]);
      }
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *BackSubCoreDP_get_component(BackSubCoreDP *self, PyObject *args)
{
  PyArrayObject *post_mu;
  PyArrayObject *count;
  if (!PyArg_ParseTuple(args, "O!O!", &PyArray_Type, &post_mu, &PyArray_Type, &count))
    return NULL;

  int y, x, c, i;
  for (y = 0; y < self->height; y++)
  {
    for (x = 0; x < self->width; x++)
    {
      char *data = (char *)PyArray_DATA(post_mu);
      npy_intp *strides = PyArray_STRIDES(post_mu);
      char *count_data = (char *)PyArray_DATA(count);
      npy_intp *count_strides = PyArray_STRIDES(count);
      float *count_ptr = (float *)(count_data + y * count_strides[0] + x * count_strides[1]);
      float *mu = (float *)(data + y * strides[0] + x * strides[1]);
      float min_mu = 10000;
      for (c = 0; c < self->component_cap; c++)
      {
        Component *com = GetComponent(self, y, x, c);
        count_ptr[c] = com->count;
        if (com->count > 3 && com->mu[0] < min_mu)
        {
            min_mu = com->mu[0];
            for (i = 0; i < 3; i++)
                mu[i] = com->mu[i] + self->prior_mu[i];
        }
      }
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}

static PyMethodDef BackSubCoreDP_methods[] =
    {
        // 函数列表： 分别包括函数名，函数体，参数，函数说明
        {"setup", (PyCFunction)BackSubCoreDP_setup, METH_VARARGS, "Sets the width, height and maximum number of components per pixel; the density estimates are reset."},
        {"set_prior_mu", (PyCFunction)BackSubCoreDP_set_prior_mu, METH_VARARGS, "Sets the mean of the prior."},
        {"set_prior_sigma2", (PyCFunction)BackSubCoreDP_set_prior_sigma2, METH_VARARGS, "Sets the sigma squared (variance) of the prior."},
        {"prior_update", (PyCFunction)BackSubCoreDP_prior_update, METH_VARARGS, "Updates the prior, in a way that is safe to be done during runtime, i.e. it also goes through and updates the rest of the model accordingly."},
        {"process", (PyCFunction)BackSubCoreDP_process, METH_VARARGS, "Given two inputs - a rgb frame indexed as [y,x,component] and a float32 output, indexed as [y,x]. It updates the model and writes the probability of seeing each pixel value into the output."},
        {"light_update", (PyCFunction)BackSubCoreDP_light_update, METH_VARARGS, "Given 3 floats, corresponding to red, green and blue - multiplies the means of all the components by these values - this allows the background model to track lighting changes."},
        {"background", (PyCFunction)BackSubCoreDP_background, METH_VARARGS, "Given an output float32 rgb array this fills it with the current mode of the per-pixel density estimates."},
        {"make_mask", (PyCFunction)BackSubCoreDP_make_mask, METH_VARARGS, "Helper method that is given 3 inputs: a rgb frame, a probability array, and a mask - it then uses the first two to fill in the third. Uses a two-label belief propagation implimentation that regularises the mask."},
        {"set_component", (PyCFunction)BackSubCoreDP_set_component, METH_VARARGS, "Helper method that set component mu and count directly"},
        {"get_component", (PyCFunction)BackSubCoreDP_get_component, METH_VARARGS, "Helper method that get component mu and count directly"},
        {NULL}};

static PyTypeObject BackSubCoreDPType =
    {
        PyVarObject_HEAD_INIT(NULL, 0) "backsub_dp_c.BackSubCoreCP",                                                                                                                                                                                 /*tp_name*/
        sizeof(BackSubCoreDP),                                                                                                                                                                                                                       /*tp_basicsize*/
        0,                                                                                                                                                                                                                                           /*tp_itemsize*/
        (destructor)BackSubCoreDP_dealloc,                                                                                                                                                                                                           /*tp_dealloc*/
        0,                                                                                                                                                                                                                                           /*tp_print*/
        0,                                                                                                                                                                                                                                           /*tp_getattr*/
        0,                                                                                                                                                                                                                                           /*tp_setattr*/
        0,                                                                                                                                                                                                                                           /*tp_compare*/
        0,                                                                                                                                                                                                                                           /*tp_repr*/
        0,                                                                                                                                                                                                                                           /*tp_as_number*/
        0,                                                                                                                                                                                                                                           /*tp_as_sequence*/
        0,                                                                                                                                                                                                                                           /*tp_as_mapping*/
        0,                                                                                                                                                                                                                                           /*tp_hash */
        0,                                                                                                                                                                                                                                           /*tp_call*/
        0,                                                                                                                                                                                                                                           /*tp_str*/
        0,                                                                                                                                                                                                                                           /*tp_getattro*/
        0,                                                                                                                                                                                                                                           /*tp_setattro*/
        0,                                                                                                                                                                                                                                           /*tp_as_buffer*/
        Py_TPFLAGS_DEFAULT,                                                                                                                                                                                                                          /*tp_flags*/
        "Impliments a background subtraction algorithm based on mixtures of Gaussians in a Dirchlet process mixture - this provides a basic interface with incomplete functionality, that needs to be encapsulated with something nicer in python.", /* tp_doc */
        0,                                                                                                                                                                                                                                           /* tp_traverse */
        0,                                                                                                                                                                                                                                           /* tp_clear */
        0,                                                                                                                                                                                                                                           /* tp_richcompare */
        0,                                                                                                                                                                                                                                           /* tp_weaklistoffset */
        0,                                                                                                                                                                                                                                           /* tp_iter */
        0,                                                                                                                                                                                                                                           /* tp_iternext */
        BackSubCoreDP_methods,                                                                                                                                                                                                                       /* tp_methods */
        BackSubCoreDP_members,                                                                                                                                                                                                                       /* tp_members */
        0,                                                                                                                                                                                                                                           /* tp_getset */
        0,                                                                                                                                                                                                                                           /* tp_base */
        0,                                                                                                                                                                                                                                           /* tp_dict */
        0,                                                                                                                                                                                                                                           /* tp_descr_get */
        0,                                                                                                                                                                                                                                           /* tp_descr_set */
        0,                                                                                                                                                                                                                                           /* tp_dictoffset */
        0,                                                                                                                                                                                                                                           /* tp_init */
        0,                                                                                                                                                                                                                                           /* tp_alloc */
        BackSubCoreDP_new,                                                                                                                                                                                                                           /* tp_new */
};

static PyMethodDef backsub_dp_c_methods[] =
    {
        {NULL}};

static struct PyModuleDef backsub_dp_c_module = {
    PyModuleDef_HEAD_INIT,
    "backsub_dp_c",
    "Provides a background subtraction algorithm based on a Dirichlet process Gaussian mixture model for each pixel.",
    -1,
    backsub_dp_c_methods,
};

PyMODINIT_FUNC PyInit_backsub_dp_c(void)
{
  PyObject *m;

  if (PyType_Ready(&BackSubCoreDPType) < 0)
    return NULL;

  m = PyModule_Create(&backsub_dp_c_module);
  if (m == NULL)
    return NULL;

  /* Initialize the NumPy C-API. import_array() will set an exception on failure; check and return NULL. */
  import_array();
  if (PyErr_Occurred())
  {
    Py_DECREF(m);
    return NULL;
  }

  Py_INCREF(&BackSubCoreDPType);
  if (PyModule_AddObject(m, "BackSubCoreDP", (PyObject *)&BackSubCoreDPType) < 0)
  {
    Py_DECREF(&BackSubCoreDPType);
    Py_DECREF(m);
    return NULL;
  }

  return m;
}

'''c++

'''

import numpy as np
def normalize(im):
 # Verify relative chromaticity before using the brightest orange pixels to normalize exposure.
 red,green,blue=im.astype(np.float32).transpose(2,0,1)
 mask=(red>60)&(green>.35*red)&(green<.73*red)&(blue<.32*red)
 out=np.zeros_like(im)
 if mask.sum()<300:return out
 peak=np.percentile(red[mask],99)
 out[mask&(red>.90*peak)]=[240,130,45]
 return out


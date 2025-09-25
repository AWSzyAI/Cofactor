import torch
import esm
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import re
import seaborn as sns
import requests
from bs4 import BeautifulSoup

df = pd.read_excel('../data/uniprotkb_Enzyme_AND_reviewed_true_2024_08_12.xlsx')


#!/usr/bin/env python

import sys
import os
import subprocess
import argparse
import wget

base_dir = 'https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu'
this_dir = os.getcwd()

dates = [];
dates.append('2012-01-08')
dates.append('2012-01-15')
dates.append('2012-01-22')
dates.append('2012-02-02')
dates.append('2012-02-04')
dates.append('2012-02-05')
dates.append('2012-02-12')
dates.append('2012-02-18')
dates.append('2012-02-19')
dates.append('2012-03-17')
dates.append('2012-03-25')
dates.append('2012-03-31')
dates.append('2012-04-29')
dates.append('2012-05-11')
dates.append('2012-05-26')
dates.append('2012-06-15')
dates.append('2012-08-04')
dates.append('2012-08-20')
dates.append('2012-09-28')
dates.append('2012-10-28')
dates.append('2012-11-04')
dates.append('2012-11-16')
dates.append('2012-11-17')
dates.append('2012-12-01')
dates.append('2013-01-10')
dates.append('2013-02-23')
dates.append('2013-04-05')

def ensure_output_dir(out_dir):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)


def main (args):

    getopt = argparse.ArgumentParser(description='Download NCLT dataset')
    getopt.add_argument('--all', action='store_true',
            help='Download all data types')
    getopt.add_argument('--lb3', action='store_true',
            help='Download Ladybug3 Images')
    getopt.add_argument('--sen', action='store_true',
            help='Download sensor data (includes odometry)')
    getopt.add_argument('--vel', action='store_true',
            help='Download velodyne data')
    getopt.add_argument('--hokuyo', action='store_true',
            help='Download hokuyo data')
    getopt.add_argument('--gt', action='store_true',
            help='Download ground truth')
    getopt.add_argument('--gt_cov', action='store_true',
            help='Download ground truth covariance')
    getopt.add_argument('--date', help='Download specific date')
    args = getopt.parse_args()

    if not args.all and not args.lb3 and not args.sen and not args.vel and not args.gt and not args.gt_cov:
        print("No data type specified. Use --help to see options.")

    for date in dates:
        if args.date is not None and args.date != date:
            continue
        if args.lb3 or args.all:
            ensure_output_dir('images')
            file_path = f'/images/{date}_lb3.tar.gz'
            url = base_dir + file_path
            output_file = os.path.join(this_dir, "images", f"{date}_lb3.tar.gz")
            wget.download(url, out=output_file)
        if args.sen or args.all:
            ensure_output_dir('sensor_data')
            file_path = f'/sensor_data/{date}_sen.tar.gz'
            url = base_dir + file_path
            output_file = os.path.join(this_dir, "sensor_data", f"{date}_sen.tar.gz")
            wget.download(url, out=output_file)
        if args.vel or args.all:
            ensure_output_dir('velodyne_data')
            file_path = f'/velodyne_data/{date}_vel.tar.gz'
            url = base_dir + file_path
            output_file = os.path.join(this_dir, "velodyne_data" , f'{date}_vel.tar.gz')
            wget.download(url, out=output_file)
        if args.hokuyo or args.all:
            ensure_output_dir('hokuyo_data')
            file_path = f'/hokuyo_data/{date}_hokuyo.tar.gz'
            url = base_dir + file_path
            output_file = os.path.join(this_dir, 'hokuyo_data', f'{date}_hokuyo.tar.gz')
            wget.download(url, out=output_file)
        if args.gt or args.all:
            ensure_output_dir('ground_truth')
            file_path = f'/ground_truth/groundtruth_{date}.csv'
            url = base_dir + file_path
            output_file = os.path.join(this_dir, 'ground_truth', f'groundtruth_{date}.csv')
            wget.download(url, out=output_file)
        if args.gt_cov or args.all:
            ensure_output_dir('ground_truth_cov')
            file_path = f'/covariance/cov_{date}.csv'
            url = base_dir + file_path
            output_file = os.path.join(this_dir, 'ground_truth_cov', f'gt_cov_{date}.csv')
            wget.download(url, out=output_file)

    return 0

if __name__ == '__main__':
    sys.exit (main(sys.argv))
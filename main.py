from flask import Flask, render_template, Response,redirect,request,url_for
from camera import VideoCamera
import os
from werkzeug import secure_filename
from virtual import *

CART=[]
shirt='0'
goggl='0'
pant='0'

app = Flask(__name__)
app.secret_key = '1234'
app.config["CACHE_TYPE"] = "null"
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

@app.route('/checkOut')
def checkOut():
	return render_template('checkout.html')

@app.route('/tryon/<file_path>',methods = ['POST', 'GET'])
def tryon(file_path):
	file_path = file_path.replace(',','/')
	print("File path="+file_path)
	os.system('python tryOn.py ' + file_path)
	return redirect('http://127.0.0.1:5000/',code=302, Response=None)

@app.route('/tryall',methods = ['POST', 'GET'])
def tryall():
		CART = request.form['mydata'].replace(',', '/')
		print("Cart=="+CART)
		os.system('python test.py ' + CART)
		render_template('checkout.html', message='')


@app.route('/')
def indexx():
	return render_template('index.html')

@app.route('/index')
def index():
	global goggl,pant,shirt
	goggl = '0'
	pant = '0'
	shirt = '0'
	return render_template('index.html')

@app.route('/video')
def viodeo():
	return render_template('video.html')

@app.route('/contact')
def contact():
	return render_template('contact.html')

@app.route('/about')
def about():
	return render_template('about.html')

@app.route('/features')
def features():
	return render_template('features.html')

@app.route("/tshirt",methods = ['POST', 'GET'])
def tshirt():
	global shirt,pant,goggl
	if request.method == 'POST':
		shirt = request.form['products']
		print(shirt)
		return redirect(url_for('trouser'))
	return render_template('tshirt.html')

@app.route("/trouser",methods = ['POST', 'GET'])
def trouser():
	global shirt,pant,goggl
	if request.method == 'POST':
		pant = request.form['products']
		print(pant)
		return redirect(url_for('goggle'))
	return render_template('trouser.html')

@app.route("/goggle",methods = ['POST', 'GET'])
def goggle():
	global shirt,pant,goggl
	if request.method == 'POST':
		goggl = request.form['products']
		print(goggl)
		#return redirect(url_for('image'))
	return render_template('goggle.html')

@app.route('/image', methods=['GET', 'POST'])
def image():
	if request.method=='POST':
		savepath = r'static/images/'
		f = request.files['doc']
		f.save(os.path.join(savepath,(secure_filename('test.jpg'))))
		return redirect(url_for('image_test'))
	return render_template('image.html')

@app.route('/image_test', methods=['GET', 'POST'])
def image_test():
	global shirt,pant,goggl
	print(shirt,goggl,pant)
	human_image = cv2.imread('static/images/test.jpg')
	human_image = virtualroom(human_image,goggl,pant,shirt)
	cv2.imwrite('static/images/processed.jpg',human_image)
	return render_template('image_test.html')

# def gen(camera):
#     while True:
#         frame = camera.get_frame()
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

# @app.route("/cart/<file_path>",methods = ['POST', 'GET'])
# def cart(file_path):
#     global CART
#     file_path = file_path.replace(',','/')
#     print("ADDED", file_path)
#     CART.append(file_path)
#     return render_template("checkout.html")

@app.route('/video_feed')
def video_feed():
	global shirt,pant,goggl
	return Response(video_stream(goggl,pant,shirt),
					mimetype='multipart/x-mixed-replace; boundary=frame')

# No caching at all for API endpoints.
@app.after_request
def add_header(response):
	# response.cache_control.no_store = True
	response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
	response.headers['Pragma'] = 'no-cache'
	response.headers['Expires'] = '-1'
	return response

if __name__ == '__main__' and run:
	app.run()
	

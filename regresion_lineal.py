import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pandasgui import show
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
#Aquí se crean datos ficticios 

n = 100 #Numero de datos

#Generar valores para la cantidad de fertilizante (X) en un rango de 0 a 100 kg

np.random.seed(42) #Esto nos permite reproducibilidad 
fertilizante = np.random.uniform(0,100, n)

#Definir una relacion lineal con ruido aleatorio para la cantidad de papas (Y)
#Supongamos que por cada  1kg de fertilizante obtendremos 0.8 toneladas
#Y agregamos un poco de ruido normal para simular variedad natural 
papas = 0.8 * fertilizante + np.random.normal(0,5, n) + 8

df = pd.DataFrame({
    'Fertilizante (kg)': fertilizante,
    'papas(toneladas)': papas
})

X = df[['Fertilizante (kg)']].values #El motivo por el que este tiene doble corchete es por que queremos mantener a X como matriz de dos dimensiones
Y = df['papas(toneladas)'].values

#print(df.head())
#print(df.info())
#print(df.describe())

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

#Definir modelo y entrenarlo
regressor = LinearRegression()
regressor.fit(X_train, y_train)

#calcular b0 y b1
b1 = regressor.coef_[0]
b0 = regressor.intercept_
print(f"""
      b1:{b1}
      b0:{b0}
        """)


#Hacer la predicción
y_pred = regressor.predict(X_test)

#Calcular MSE, RMSE, R^2
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred )

print(f"""
    mse:{mse}
    rmse{rmse}
    r2:{r2}
        """)


plt.figure(figsize=(10,6))

#Scatter plot del ser de entrenamiento

plt.scatter(X_train, y_train, color="blue", label="Datos de entrenamiento")

#Sacetter plot para el set de prueba

plt.scatter(X_test, y_test, color="green", label="Datos de prueba")

plt.plot(X_train, regressor.predict(X_train), color="red", label="linea de regresion")

plt.title("Regresion lineal: Fertilizante vs produccion de papas")
plt.xlabel("Fertilizante (kg)")
plt.ylabel("papas (toneladas)")

plt.show()
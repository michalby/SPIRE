/* SPIRE - Structure Projection Image Recognition Environment
 * Copyright (C) 2021 Tobias Hain
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see https://www.gnu.org/licenses.
 */

#include <QApplication>
#include <QDir>
#include <QFileInfo>
#include <ctime>
#include "qt_gui.hpp"
#include "global_settings.hpp"

int main( int argc, char *argv[]){
  
  QApplication app( argc, argv );

  QLocale default_locale = QLocale();
		       
  app.setWindowIcon(QIcon(":/resources/icon/icon.ico"));

  std::string settings_file = "global_settings.conf";

#ifdef __APPLE__
  // When started from Finder the working directory is "/", so fall back to
  // the copy of global_settings.conf shipped inside SPIRE.app/Contents/Resources
  // and start file dialogs/default outputs in the user's home folder.
  if( !QFileInfo::exists( QString::fromStdString( settings_file ) ) ){
    QString bundled = QCoreApplication::applicationDirPath() + "/../Resources/global_settings.conf";
    if( QFileInfo::exists( bundled ) ){
      settings_file = QDir::cleanPath( bundled ).toStdString();
    }
  }
  if( QDir::currentPath() == "/" ){
    QDir::setCurrent( QDir::homePath() );
  }
#endif

  global_settings gs ( settings_file );
  GUI gui( &app, &default_locale, gs, time(NULL) );
  gui.show();
  
  return app.exec();

}
